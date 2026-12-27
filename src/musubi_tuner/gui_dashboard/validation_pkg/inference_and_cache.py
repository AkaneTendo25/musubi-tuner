from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.minimax_h3.one_frame import parse_one_frame_options

from .common import (
    _build_report,
    _effective_cache_preview_input,
    _effective_gemma_safetensors,
    _finite_float32,
    _has_any_sample_prompts,
    _has_cache_text_checkpoint,
    _has_cache_text_gemma_source,
    _has_inference_checkpoint,
    _has_inference_gemma_source,
    _has_text,
    _make_issue,
    _resolve_project_path,
    _validate_extra_args,
    _validate_gemma_quantization_combo,
)
from .h3_dataset import (
    _h3_cache_route_settings,
    _h3_conditioner_extra_args,
    _h3_required_vaes,
    _validate_h3_cache_image_sizing,
    _validate_h3_cache_route_identity,
    _validate_h3_cache_shards,
    _validate_h3_dataset_entry,
)


def _validate_sample_prompt_path(
    config: ProjectConfig, raw_path: str | None, *, errors: list[dict[str, Any]], field: str, label: str, page: str
) -> None:
    sample_prompts_path = _resolve_project_path(config, raw_path)
    if sample_prompts_path is not None and not sample_prompts_path.exists():
        errors.append(
            _make_issue(
                "error",
                field,
                f"{label} file not found: {sample_prompts_path}",
                label=label,
                page=page,
            )
        )


def validate_cache_latents_config(config: ProjectConfig) -> dict[str, Any]:
    c = config.caching
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    _validate_extra_args(c.cache_latents_extra_args, "caching.cache_latents_extra_args", errors)
    if c.model_type == "minimax_h3":
        _validate_h3_cache_shards(c, errors)
        effective, route_error = _h3_cache_route_settings(c, route="latent")
        if route_error:
            errors.append(
                _make_issue("error", "caching.cache_latents_extra_args", f"Invalid cache arguments: {route_error}", page="caching")
            )
        _validate_h3_cache_image_sizing(effective, errors)
        requires_video, requires_audio = _h3_required_vaes(config)
        if (
            any(entry.fp_1f_clean_indices is not None for entry in (*config.dataset.datasets, *config.dataset.validation_datasets))
            and not effective.one_frame
        ):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_one_frame",
                    "Datasets with fp_1f_clean_indices require H3 one-frame caching.",
                    label="H3 One Frame",
                    page="caching",
                )
            )
        if requires_video and not _has_text(c.h3_video_vae):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_video_vae",
                    "MiniMax H3 video VAE is required by the configured visual targets or references.",
                    label="H3 Video VAE",
                    page="caching",
                )
            )
        if requires_audio and not _has_text(c.h3_audio_vae):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_audio_vae",
                    "MiniMax H3 audio VAE is required by the configured audio targets or references.",
                    label="H3 Audio VAE",
                    page="caching",
                )
            )
        if not config.dataset.datasets and not config.dataset.validation_datasets:
            errors.append(
                _make_issue(
                    "error",
                    "dataset.datasets",
                    "Add at least one H3 training or validation dataset before caching latents.",
                    label="Datasets",
                    page="dataset",
                )
            )
        for collection, rows in (
            ("datasets", config.dataset.datasets),
            ("validation_datasets", config.dataset.validation_datasets),
        ):
            for index, entry in enumerate(rows):
                _validate_h3_dataset_entry(
                    entry,
                    index,
                    errors=errors,
                    warnings=warnings,
                    collection=collection,
                    one_frame=effective.one_frame,
                )
        if effective.h3_image_mode != "none" and effective.task != "fl2va":
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_image_mode",
                    "H3 conditioned-image caching requires the FL2VA task.",
                    label="H3 Image Mode",
                    page="caching",
                )
            )
        if effective.one_frame and effective.h3_image_mode != "none":
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_one_frame",
                    "H3 native one-frame caching cannot be combined with legacy conditioned-image mode.",
                    label="H3 One Frame",
                    page="caching",
                )
            )
        if effective.h3_image_frame_count is not None and (
            effective.h3_image_frame_count < 5 or (effective.h3_image_frame_count - 5) % 17 != 0
        ):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_image_frame_count",
                    "H3 image frame count must satisfy frame_count % 17 == 5.",
                    label="H3 Image Frame Count",
                    page="caching",
                )
            )
        return _build_report(errors, warnings)

    if c.precache_sample_latents and not _has_any_sample_prompts(config):
        errors.append(
            _make_issue(
                "error",
                "caching.sample_prompts",
                "Define sample prompts on the Samples page or set an external prompts file before precaching sample latents.",
                label="Sample Prompts",
                page="caching",
            )
        )

    _validate_sample_prompt_path(
        config,
        c.sample_prompts,
        errors=errors,
        field="caching.sample_prompts",
        label="Caching Sample Prompts",
        page="caching",
    )
    _validate_sample_prompt_path(
        config,
        config.training.sample_prompts,
        errors=errors,
        field="training.sample_prompts",
        label="Sample Prompts",
        page="training",
    )

    return _build_report(errors, warnings)


def validate_cache_text_config(config: ProjectConfig) -> dict[str, Any]:
    c = config.caching
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    _validate_extra_args(c.cache_text_extra_args, "caching.cache_text_extra_args", errors)
    if c.model_type == "minimax_h3":
        _validate_h3_cache_shards(c, errors)
        effective, route_error = _h3_cache_route_settings(c)
        if route_error:
            errors.append(
                _make_issue("error", "caching.cache_text_extra_args", f"Invalid cache arguments: {route_error}", page="caching")
            )
        _validate_h3_cache_image_sizing(effective, errors)
        text_quantization, text_streams, scaled_mm, text_device, extra_error = _h3_conditioner_extra_args(
            c.cache_text_extra_args,
            c.h3_text_encoder_quantization,
            c.h3_text_encoder_blocks_to_stream,
            c.h3_nvfp4_scaled_mm,
            c.device,
            route="cache",
        )
        if extra_error:
            errors.append(
                _make_issue(
                    "error", "caching.cache_text_extra_args", f"Invalid text-cache extra arguments: {extra_error}", page="caching"
                )
            )
        if not _has_text(c.h3_text_encoder):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_text_encoder",
                    "MiniMax H3 text encoder is required.",
                    label="H3 Text Encoder",
                    page="caching",
                )
            )
        if c.h3_text_encoder_dtype != "bfloat16":
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_text_encoder_dtype",
                    "MiniMax H3 Qwen3-VL conditioning and cache outputs require bfloat16.",
                    label="H3 Text Encoder Dtype",
                    page="caching",
                )
            )
        if text_quantization != "none" and text_device and not text_device.lower().startswith("cuda"):
            errors.append(
                _make_issue(
                    "error",
                    "caching.device",
                    "MiniMax H3 quantized text-encoder modes require a CUDA device.",
                    label="Device",
                    page="caching",
                )
            )
        if not 0 <= text_streams <= 50:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_text_encoder_blocks_to_stream",
                    "H3 text-encoder streamed blocks must be between 0 and 50.",
                    label="H3 Text Encoder Blocks To Stream",
                    page="caching",
                )
            )
        if text_streams and text_quantization in {"int8", "nf4"}:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_text_encoder_blocks_to_stream",
                    "Qwen block streaming supports BF16 and NVFP4, not bitsandbytes INT8/NF4.",
                    label="H3 Text Encoder Blocks To Stream",
                    page="caching",
                )
            )
        if scaled_mm and text_quantization != "nvfp4_awq":
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_nvfp4_scaled_mm",
                    "H3 NVFP4 scaled_mm requires NVFP4/AWQ text-encoder quantization.",
                    label="H3 NVFP4 scaled_mm",
                    page="caching",
                )
            )
        if c.h3_text_visual_max_pixels < 0:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_text_visual_max_pixels",
                    "H3 text visual pixel cap must be non-negative.",
                    label="H3 Text Visual Max Pixels",
                    page="caching",
                )
            )
        if c.h3_text_visual_max_tokens < 0:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_text_visual_max_tokens",
                    "H3 text visual token cap must be non-negative.",
                    label="H3 Text Visual Max Tokens",
                    page="caching",
                )
            )
        if effective.h3_image_mode != "none" and effective.task != "fl2va":
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_image_mode",
                    "H3 conditioned-image text caching requires the FL2VA task.",
                    label="H3 Image Mode",
                    page="caching",
                )
            )
        if effective.one_frame and effective.h3_image_mode != "none":
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_one_frame",
                    "H3 native one-frame caching cannot be combined with legacy conditioned-image mode.",
                    label="H3 One Frame",
                    page="caching",
                )
            )
        if effective.h3_keyframe_visuals and effective.task != "t2va":
            errors.append(_make_issue("error", "caching.h3_keyframe_visuals", "Keyframe visuals require T2VA.", page="caching"))
        teacher = effective.teacher_conditions
        if teacher and effective.task != "t2va":
            errors.append(
                _make_issue("error", "caching.h3_teacher_conditions", "Teacher conditions require the T2VA task.", page="caching")
            )
        if teacher in {"first,last", "ref"} and effective.one_frame:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_teacher_conditions",
                    "First/last and reference teachers require video targets.",
                    page="caching",
                )
            )
        if teacher and effective.h3_keyframe_visuals:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_teacher_conditions",
                    "Teacher conditions cannot be combined with keyframe visuals.",
                    page="caching",
                )
            )
        if effective.h3_reference_route != "dual":
            allowed = effective.task in {"ref2va", "ref2va_omni"} or (effective.task == "fl2va" and effective.one_frame)
            if not allowed or effective.h3_image_mode != "none" or teacher:
                errors.append(
                    _make_issue(
                        "error",
                        "caching.h3_reference_route",
                        "A non-dual reference route requires Ref2VA or one-frame FL2VA and cannot be combined with image mode or teacher conditions.",
                        page="caching",
                    )
                )

        def incomplete_dop(settings):
            trigger = bool(settings.h3_dop_trigger.strip())
            prompt = bool(settings.h3_dop_class_prompt.strip())
            return (not trigger or prompt) if settings.h3_dop_caption_mode == "bare" else trigger != prompt

        if (
            incomplete_dop(c)
            or incomplete_dop(effective)
            or (effective.h3_dop_trigger.strip() and effective.task in {"ref2va", "ref2va_omni"})
        ):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_dop_caption_mode",
                    "DOP class mode requires both trigger and class prompt; bare mode requires only a trigger. DOP is unavailable for Ref2VA.",
                    page="caching",
                )
            )
        for collection, rows in (
            ("datasets", config.dataset.datasets),
            ("validation_datasets", config.dataset.validation_datasets),
        ):
            for index, entry in enumerate(rows):
                _validate_h3_dataset_entry(
                    entry, index, errors=errors, warnings=warnings, collection=collection, one_frame=effective.one_frame
                )
        return _build_report(errors, warnings)
    effective_gemma_safetensors = _effective_gemma_safetensors(c.gemma_safetensors, config.default_gemma_safetensors, c.gemma_root)

    if not _has_cache_text_checkpoint(config):
        errors.append(
            _make_issue(
                "error",
                "caching.ltx2_checkpoint",
                "LTX-2 Checkpoint is required.",
                label="LTX-2 Checkpoint",
                page="caching",
            )
        )
    if not _has_cache_text_gemma_source(config):
        message = "Gemma Root or Gemma Safetensors is required for text encoder caching."
        errors.append(_make_issue("error", "caching.gemma_root", message, label="Gemma Root", page="caching"))
        errors.append(_make_issue("error", "caching.gemma_safetensors", message, label="Gemma Safetensors", page="caching"))

    _validate_gemma_quantization_combo(
        errors=errors,
        gemma_load_in_8bit=c.gemma_load_in_8bit,
        gemma_load_in_4bit=c.gemma_load_in_4bit,
        gemma_safetensors=effective_gemma_safetensors,
        field_prefix="caching",
        page="caching",
    )

    if c.precache_sample_prompts and not _has_any_sample_prompts(config):
        errors.append(
            _make_issue(
                "error",
                "caching.sample_prompts",
                "Define sample prompts on the Samples page or set an external prompts file before precaching sample prompts.",
                label="Sample Prompts",
                page="caching",
            )
        )

    _validate_sample_prompt_path(
        config,
        c.sample_prompts,
        errors=errors,
        field="caching.sample_prompts",
        label="Caching Sample Prompts",
        page="caching",
    )
    _validate_sample_prompt_path(
        config,
        config.training.sample_prompts,
        errors=errors,
        field="training.sample_prompts",
        label="Sample Prompts",
        page="training",
    )

    return _build_report(errors, warnings)


def validate_cache_preview_config(config: ProjectConfig) -> dict[str, Any]:
    c = config.caching
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    preview_input = _effective_cache_preview_input(config)
    if not _has_text(preview_input):
        errors.append(
            _make_issue(
                "error",
                "caching.cache_preview_input",
                "Cache Preview Input is required, or at least one dataset must define a cache directory.",
                label="Cache Preview Input",
                page="caching",
            )
        )
    else:
        path = _resolve_project_path(config, preview_input)
        if path is not None and not path.exists():
            errors.append(
                _make_issue(
                    "error",
                    "caching.cache_preview_input",
                    f"Cache Preview Input not found: {path}",
                    label="Cache Preview Input",
                    page="caching",
                )
            )

    if c.cache_preview_decode and not _has_cache_text_checkpoint(config):
        errors.append(
            _make_issue(
                "error",
                "caching.ltx2_checkpoint",
                "LTX-2 Checkpoint is required when Decode Previews is enabled.",
                label="LTX-2 Checkpoint",
                page="caching",
            )
        )

    if c.cache_preview_limit is not None and c.cache_preview_limit < 1:
        errors.append(
            _make_issue(
                "error",
                "caching.cache_preview_limit",
                "Cache Preview Limit must be at least 1.",
                label="Preview Limit",
                page="caching",
            )
        )

    if c.cache_preview_fps <= 0:
        errors.append(
            _make_issue(
                "error",
                "caching.cache_preview_fps",
                "Cache Preview FPS must be greater than 0.",
                label="Preview FPS",
                page="caching",
            )
        )

    companion_roles = {part.strip().lower() for part in c.cache_preview_require_companions.split(",") if part.strip()}
    invalid_companion_roles = sorted(companion_roles - {"video", "audio", "text"})
    if invalid_companion_roles:
        errors.append(
            _make_issue(
                "error",
                "caching.cache_preview_require_companions",
                f"Unknown required companion role(s): {', '.join(invalid_companion_roles)}.",
                label="Required Companions",
                page="caching",
            )
        )

    if c.cache_preview_av_duration_tolerance < 0:
        errors.append(
            _make_issue(
                "error",
                "caching.cache_preview_av_duration_tolerance",
                "AV Duration Tolerance must be zero or greater.",
                label="AV Duration Tolerance",
                page="caching",
            )
        )

    return _build_report(errors, warnings)


def validate_inference_config(config: ProjectConfig) -> dict[str, Any]:
    i = config.inference
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    if i.model_type == "minimax_h3":
        from musubi_tuner.gui_dashboard.command_builder import _build_h3_inference_cmd
        from musubi_tuner.gui_dashboard.h3_inference_args import parse_h3_inference_args
        from musubi_tuner.minimax_h3.architecture import AUDIO_FLOW_SHIFT, VIDEO_FLOW_SHIFT

        _validate_h3_cache_route_identity(config, errors, warnings, consumer="inference")
        try:
            effective, parse_error = parse_h3_inference_args(_build_h3_inference_cmd(config)[3:])
        except ValueError as exc:
            effective, parse_error = None, str(exc)
        if parse_error:
            errors.append(_make_issue("error", "inference.extra_args", parse_error, page="inference"))
        if effective is not None:
            reference_fps = effective.reference_video_fps
            if (
                not math.isfinite(reference_fps)
                or reference_fps < 0
                or (effective.h3_reference_video_stride_rope and reference_fps == 0)
            ):
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_reference_video_fps",
                        "Reference FPS must be finite and non-negative, and positive with source-time RoPE.",
                        label="Reference Video FPS",
                        page="inference",
                    )
                )
        if not _has_text(i.h3_model) and (effective is None or effective.model == Path(".")):
            errors.append(
                _make_issue(
                    "error", "inference.h3_model", "MiniMax H3 model checkpoint is required.", label="H3 Model", page="inference"
                )
            )
        if effective is not None and not effective.from_file and not _has_text(effective.prompt):
            errors.append(
                _make_issue(
                    "error", "inference.prompt", "Enter a prompt or choose a prompt file.", label="Prompt", page="inference"
                )
            )
        elif effective is not None and effective.prompt and effective.from_file:
            errors.append(
                _make_issue("error", "inference.from_file", "A prompt file cannot be combined with a prompt.", page="inference")
            )
        if effective is not None:
            if effective.from_file and effective.inspect:
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_inspect",
                        "Inspect does not support prompt files; remove inspect or use a single prompt. Batch mode would generate files.",
                        page="inference",
                    )
                )
            sampler_error = None
            if not math.isfinite(effective.sde_eta) or not 0 <= effective.sde_eta <= 1:
                sampler_error = "SDE eta must be finite and between 0 and 1."
            elif not math.isfinite(effective.res_c2) or not 0 < effective.res_c2 <= 1:
                sampler_error = "RES node c2 must be finite and in (0, 1]."
            elif effective.sampler != "sde" and effective.sde_eta != 0:
                sampler_error = "SDE eta requires the SDE sampler."
            elif effective.sampler != "res_2s" and effective.res_c2 != 0.5:
                sampler_error = "RES node c2 requires the res_2s sampler."
            elif not all(math.isfinite(shift) and shift > 0 for shift in (effective.video_shift, effective.audio_shift)):
                sampler_error = "Video and audio flow shifts must be finite and positive."
            if sampler_error and not effective.inspect:
                errors.append(_make_issue("error", "inference.h3_sampler", sampler_error, page="inference"))
            references = (
                effective.reference_image
                or effective.reference_video
                or effective.reference_audio
                or effective.guide_image
                or effective.guide_video
                or effective.guide_audio
            )
            if (
                references
                and not effective.inspect
                and (
                    effective.sampler != "euler"
                    or effective.base_schedule != "linear"
                    or effective.sde_eta != 0.0
                    or effective.res_c2 != 0.5
                    or effective.video_shift != VIDEO_FLOW_SHIFT
                    or effective.audio_shift != AUDIO_FLOW_SHIFT
                )
            ):
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_sampler",
                        "Ref2VA requires Euler, a linear schedule, default flow shifts, eta 0, and c2 0.5.",
                        page="inference",
                    )
                )
            if not effective.inspect and len(effective.h3_learned_context_multiplier) > len(effective.h3_learned_context):
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_learned_context_multipliers",
                        "There cannot be more learned-context multipliers than context files.",
                        page="inference",
                    )
                )
            if not effective.inspect and not all(_finite_float32(value) for value in effective.h3_learned_context_multiplier):
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_learned_context_multipliers",
                        "Learned-context multipliers must be finite in float32.",
                        page="inference",
                    )
                )
            if effective.h3_target_noise_coupling == "shared" and not effective.from_file:
                try:
                    targets, _ = parse_one_frame_options(effective.one_frame)
                    if effective.frame_count != 1 or not isinstance(targets, tuple):
                        raise ValueError("Shared noise requires one-frame target_indices.")
                except ValueError as exc:
                    errors.append(_make_issue("error", "inference.h3_target_noise_coupling", str(exc), page="inference"))
        if effective is not None and not effective.inspect:
            required_components = [
                ("h3_text_encoder", effective.text_encoder, "H3 Text Encoder"),
                ("h3_video_vae", effective.vae, "H3 Video VAE"),
            ]
            image_output = (effective.h3_image_mode != "none" or effective.frame_count == 1) and (
                effective.output.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
            )
            if not effective.from_file and not image_output:
                required_components.append(("h3_audio_vae", effective.audio_vae, "H3 Audio VAE"))
            for field, value, label in required_components:
                if value is None:
                    errors.append(
                        _make_issue("error", f"inference.{field}", f"{label} is required.", label=label, page="inference")
                    )
        elif effective is None and not i.h3_inspect:
            for field, fallback, label in (
                ("h3_text_encoder", config.caching.h3_text_encoder, "H3 Text Encoder"),
                ("h3_video_vae", config.caching.h3_video_vae, "H3 Video VAE"),
            ):
                if not _has_text(getattr(i, field)) and not _has_text(fallback):
                    errors.append(
                        _make_issue("error", f"inference.{field}", f"{label} is required.", label=label, page="inference")
                    )
        if (
            effective is not None
            and not effective.from_file
            and effective.frame_count is None
            and effective.h3_image_mode == "none"
            and not 5 <= effective.duration <= 15
        ):
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_duration",
                    "MiniMax H3 duration must be between 5 and 15 seconds.",
                    label="Duration",
                    page="inference",
                )
            )
        if (
            effective is not None
            and not effective.from_file
            and effective.frame_count is not None
            and (effective.frame_count != 1 and (effective.frame_count < 5 or (effective.frame_count - 5) % 17))
        ):
            errors.append(
                _make_issue(
                    "error", "inference.h3_frame_count", "Frame count must be 1 or 5 plus a multiple of 17.", page="inference"
                )
            )
        if effective is not None and not effective.from_file and effective.frame_count == 1 and effective.h3_image_mode != "none":
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_one_frame",
                    "H3 native one-frame inference cannot be combined with legacy conditioned-image mode.",
                    label="H3 One Frame",
                    page="inference",
                )
            )
        if effective is not None and not effective.from_file and effective.one_frame is not None and effective.frame_count != 1:
            errors.append(
                _make_issue("error", "inference.h3_one_frame", "One-frame placement requires frame count 1.", page="inference")
            )
        if effective is not None and not effective.from_file:
            condition_images = effective.condition_image
            aliases = [path for path in (effective.first_frame, effective.last_frame) if path] if effective.frame_count == 1 else []
            if condition_images and aliases:
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_condition_images",
                        "Use ordered condition images or the first/last aliases, not both.",
                        label="Condition Images",
                        page="inference",
                    )
                )
            condition_count = len(condition_images or aliases)
            if condition_images and effective.frame_count != 1:
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_condition_images",
                        "One-frame condition images require H3 one-frame inference.",
                        label="Condition Images",
                        page="inference",
                    )
                )
            try:
                if effective.frame_count == 1:
                    _, control_indices = parse_one_frame_options(effective.one_frame)
                    if condition_count and (control_indices is None or len(control_indices) != condition_count):
                        raise ValueError(
                            f"one-frame inference has {condition_count} condition images but "
                            f"{0 if control_indices is None else len(control_indices)} control indices"
                        )
                    if not condition_count and control_indices is not None:
                        raise ValueError("one-frame control indices require condition images")
            except ValueError as exc:
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_one_frame_options",
                        str(exc),
                        label="One Frame Options",
                        page="inference",
                    )
                )
        if (i.width is None) != (i.height is None):
            errors.append(
                _make_issue(
                    "error",
                    "inference.width",
                    "H3 explicit canvas requires both width and height.",
                    label="H3 Canvas",
                    page="inference",
                )
            )
        if i.fp8_base and i.h3_int8_convrot_base:
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_int8_convrot_base",
                    "Choose scaled FP8 or pruned INT8 ConvRot, not both.",
                    label="H3 Quantized Base",
                    page="inference",
                )
            )
        if not 0 <= i.h3_blocks_to_swap <= 50:
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_blocks_to_swap",
                    "H3 inference block swap count must be between 0 and 50.",
                    label="H3 Blocks To Swap",
                    page="inference",
                )
            )
        if i.h3_block_swap_ring_size < 1:
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_block_swap_ring_size",
                    "H3 block-swap ring size must be at least 1.",
                    label="H3 Block Swap Ring Size",
                    page="inference",
                )
            )
        effective_text_quantization, effective_text_streams, effective_scaled_mm = i.effective_h3_text_encoder_settings(
            config.caching
        )
        effective_text_quantization, effective_text_streams, effective_scaled_mm, _, extra_error = _h3_conditioner_extra_args(
            i.extra_args, effective_text_quantization, effective_text_streams, effective_scaled_mm, i.device, route="inference"
        )
        if extra_error:
            errors.append(
                _make_issue("error", "inference.extra_args", f"Invalid inference extra arguments: {extra_error}", page="inference")
            )
        if not 0 <= effective_text_streams <= 50:
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_text_encoder_blocks_to_stream",
                    "H3 text-encoder streamed blocks must be between 0 and 50.",
                    label="H3 Text Encoder Blocks To Stream",
                    page="inference",
                )
            )
        if effective_text_streams and effective_text_quantization in {"int8", "nf4"}:
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_text_encoder_blocks_to_stream",
                    "Qwen block streaming supports BF16 and NVFP4, not bitsandbytes INT8/NF4.",
                    label="H3 Text Encoder Blocks To Stream",
                    page="inference",
                )
            )
        if effective_scaled_mm and effective_text_quantization != "nvfp4_awq":
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_nvfp4_scaled_mm",
                    "H3 NVFP4 scaled_mm requires NVFP4/AWQ text-encoder quantization.",
                    label="H3 NVFP4 scaled_mm",
                    page="inference",
                )
            )
        if i.h3_text_visual_max_pixels is not None and i.h3_text_visual_max_pixels < 0:
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_text_visual_max_pixels",
                    "H3 text visual pixel cap must be non-negative.",
                    label="H3 Text Visual Max Pixels",
                    page="inference",
                )
            )
        if i.h3_text_visual_max_tokens is not None and i.h3_text_visual_max_tokens < 0:
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_text_visual_max_tokens",
                    "H3 text visual token cap must be non-negative.",
                    label="H3 Text Visual Max Tokens",
                    page="inference",
                )
            )
        if effective is not None and not effective.from_file and effective.h3_image_mode == "first":
            if not _has_text(effective.first_frame):
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_first_frame",
                        "H3 first-image mode requires a first-frame image.",
                        label="First Frame",
                        page="inference",
                    )
                )
            if _has_text(effective.last_frame) and effective.last_frame != effective.first_frame:
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_last_frame",
                        "H3 first-image mode does not accept a different last-frame image.",
                        label="Last Frame",
                        page="inference",
                    )
                )
        if (
            effective is not None
            and not effective.from_file
            and effective.h3_image_mode == "first_last"
            and not (_has_text(effective.first_frame) and _has_text(effective.last_frame))
        ):
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_image_mode",
                    "H3 first/last-image mode requires both endpoint images.",
                    label="H3 Image Mode",
                    page="inference",
                )
            )
        if (
            effective is not None
            and not effective.from_file
            and effective.h3_image_mode != "none"
            and effective.frame_count is None
            and (effective.h3_image_frame_count < 5 or (effective.h3_image_frame_count - 5) % 17 != 0)
        ):
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_image_frame_count",
                    "H3 image frame count must satisfy frame_count % 17 == 5.",
                    label="H3 Image Frame Count",
                    page="inference",
                )
            )
        if (
            effective is not None
            and not effective.from_file
            and effective.h3_image_mode != "none"
            and not (0 <= effective.h3_select_frame < (effective.frame_count or effective.h3_image_frame_count))
        ):
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_select_frame",
                    "H3 selected output frame must be inside the generated image-frame range.",
                    label="H3 Select Frame",
                    page="inference",
                )
            )
        if effective is not None and not effective.from_file and _has_text(effective.prompt):
            from musubi_tuner.minimax_h3_generate_video import request_from_args

            try:
                request_from_args(effective).validate(check_files=False)
            except (TypeError, ValueError) as exc:
                message = str(exc)
                lower = message.lower()
                if "reference-video" in lower or "reference_video_fps" in lower:
                    field = "inference.h3_reference_video_fps"
                elif "reference route" in lower:
                    field = "inference.h3_reference_route"
                elif "keyframe" in lower or "first frame may" in lower:
                    field = "inference.h3_keyframes"
                elif "guide" in lower:
                    field = "inference.h3_guide_images"
                elif "noise coupling" in lower:
                    field = "inference.h3_target_noise_coupling"
                elif "one-frame" in lower or "--one_frame" in lower or "condition_image" in lower:
                    field = "inference.h3_one_frame_options"
                elif "frame_count" in lower or "frame count" in lower:
                    field = "inference.h3_frame_count"
                elif "duration" in lower:
                    field = "inference.h3_duration"
                elif "--first_frame" in lower:
                    field = "inference.h3_first_frame"
                elif "--last_frame" in lower:
                    field = "inference.h3_last_frame"
                else:
                    field = "inference"
                if not any(issue.get("field") == field for issue in errors):
                    errors.append(_make_issue("error", field, message, page="inference"))
        return _build_report(errors, warnings)
    effective_gemma_safetensors = _effective_gemma_safetensors(i.gemma_safetensors, config.default_gemma_safetensors, i.gemma_root)

    if not _has_inference_checkpoint(config):
        errors.append(
            _make_issue(
                "error",
                "inference.ltx2_checkpoint",
                "LTX-2 Checkpoint is required.",
                label="LTX-2 Checkpoint",
                page="inference",
            )
        )

    if not _has_text(i.prompt) and not _has_text(i.from_file):
        message = "Prompt or Sample Prompts File is required."
        errors.append(_make_issue("error", "inference.prompt", message, label="Prompt", page="inference"))
        errors.append(_make_issue("error", "inference.from_file", message, label="Sample Prompts File", page="inference"))

    if (i.sample_two_stage or i.sampling_preset == "distilled_two_stage") and not (
        _has_text(i.spatial_upsampler_path) or _has_text(getattr(i, "temporal_upsampler_path", ""))
    ):
        errors.append(
            _make_issue(
                "error",
                "inference.spatial_upsampler_path",
                "Spatial or Temporal Upsampler Path is required when Two-Stage sampling is enabled.",
                label="Upsampler Path",
                page="inference",
            )
        )

    if i.use_precached_sample_prompts and not _has_text(i.from_file):
        errors.append(
            _make_issue(
                "error",
                "inference.from_file",
                "Sample Prompts File is required when Precached sample prompts is enabled.",
                label="Sample Prompts File",
                page="inference",
            )
        )

    sample_prompts_cache_path = _resolve_project_path(config, i.sample_prompts_cache)
    if i.use_precached_sample_prompts and sample_prompts_cache_path is not None and not sample_prompts_cache_path.exists():
        errors.append(
            _make_issue(
                "error",
                "inference.sample_prompts_cache",
                f"Sample Prompts Cache file not found: {sample_prompts_cache_path}",
                label="Sample Prompts Cache",
                page="inference",
            )
        )

    if not i.use_precached_sample_prompts and not _has_inference_gemma_source(config):
        message = "Gemma Root or Gemma Safetensors is required for inference."
        errors.append(_make_issue("error", "inference.gemma_root", message, label="Gemma Root", page="inference"))
        errors.append(_make_issue("error", "inference.gemma_safetensors", message, label="Gemma Safetensors", page="inference"))

    _validate_gemma_quantization_combo(
        errors=errors,
        gemma_load_in_8bit=i.gemma_load_in_8bit,
        gemma_load_in_4bit=i.gemma_load_in_4bit,
        gemma_safetensors=effective_gemma_safetensors,
        field_prefix="inference",
        page="inference",
    )

    _validate_sample_prompt_path(
        config,
        i.from_file,
        errors=errors,
        field="inference.from_file",
        label="Sample Prompts File",
        page="inference",
    )

    return _build_report(errors, warnings)
