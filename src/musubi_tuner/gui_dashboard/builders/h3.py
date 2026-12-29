from __future__ import annotations

import argparse
import sys
from pathlib import Path

from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.gui_dashboard.toml_export import export_h3_cache_dataset_toml, export_h3_validation_dataset_toml

from .common import (
    _accelerate_launch_prefix,
    _append_compile_args,
    _append_dataloader_args,
    _append_key_value_args,
    _append_metadata_and_upload,
    _append_resume_args,
    _effective_output_dir,
    _effective_training_sample_prompts,
    _split_cli_args,
)


def _h3_cache_identity(c, *, building_cache=False):
    from musubi_tuner.gui_dashboard.h3_fft_advanced import effective_h3_text_cache

    # Cache commands append their own trailing overrides. Other workflows
    # inherit those overrides only when they refer to the shared dataset.
    if not building_cache:
        try:
            cache = effective_h3_text_cache(c, apply_overrides=True)
        except (ValueError, argparse.ArgumentError):
            # Invalid overrides belong to the cache page, not its consumers.
            pass
        else:
            if not cache._h3_gui_external_dataset:
                return cache
    return effective_h3_text_cache(c, apply_overrides=False)


def _h3_cache_common_args(cmd: list[str], section) -> None:
    if section.cache_batch_size is not None:
        cmd += ["--batch_size", str(section.cache_batch_size)]
    if section.h3_reference_image_short_edge != 2048:
        cmd += ["--reference_image_short_edge", str(section.h3_reference_image_short_edge)]
    if section.h3_reference_image_size_mode != "short_edge":
        cmd += ["--reference_image_size_mode", section.h3_reference_image_size_mode]
    if section.h3_reference_image_max_pixels:
        cmd += ["--reference_image_max_pixels", str(section.h3_reference_image_max_pixels)]
    if section.h3_reference_video_short_edge != 768:
        cmd += ["--reference_video_short_edge", str(section.h3_reference_video_short_edge)]
    if section.h3_reference_video_max_pixels != 768 * 1344:
        cmd += ["--reference_video_max_pixels", str(section.h3_reference_video_max_pixels)]
    if section.device:
        cmd += ["--device", section.device]
    if section.skip_existing:
        cmd.append("--skip_existing")
    if getattr(section, "faster_check", False):
        cmd.append("--faster_check")
    if section.faster_check_samples != 8:
        cmd += ["--faster_check_samples", str(section.faster_check_samples)]
    if section.keep_cache:
        cmd.append("--keep_cache")
    if section.num_workers is not None:
        cmd += ["--num_workers", str(section.num_workers)]
    if section.h3_num_shards != 1:
        cmd += ["--num_shards", str(section.h3_num_shards), "--shard_index", str(section.h3_shard_index)]


def _build_h3_cache_latents_cmd(config: ProjectConfig) -> list[str]:
    from ..command_builder import _find_script

    toml_path = export_h3_cache_dataset_toml(config)
    c = config.caching
    cmd = [
        sys.executable,
        "-u",
        _find_script("minimax_h3_cache_latents.py"),
        "--dataset_config",
        str(toml_path),
    ]
    if c.h3_video_vae:
        cmd += ["--vae", c.h3_video_vae]
    if c.h3_audio_vae:
        cmd += ["--audio_vae", c.h3_audio_vae]
    cmd += ["--task", _h3_cache_identity(c, building_cache=True).task]
    if c.h3_one_frame:
        cmd.append("--one_frame")
    if c.vae_dtype:
        cmd += ["--vae_dtype", c.vae_dtype]
    if c.latent_cache_dtype:
        cmd += ["--latent_cache_dtype", c.latent_cache_dtype]
    if c.h3_image_mode != "none":
        cmd += ["--h3_image_mode", c.h3_image_mode]
    if c.h3_image_frame_count is not None:
        cmd += ["--h3_image_frame_count", str(c.h3_image_frame_count)]
    if c.h3_video_vae_chunk_cache_dir:
        cmd += ["--h3_video_vae_chunk_cache_dir", c.h3_video_vae_chunk_cache_dir]
    if c.h3_loss_mask_pooling != "max":
        cmd += ["--h3_loss_mask_pooling", c.h3_loss_mask_pooling]
    if c.h3_reference_video_fps:
        cmd += ["--reference_video_fps", str(c.h3_reference_video_fps)]
    _h3_cache_common_args(cmd, c)
    for name in ("debug_mode", "console_width", "console_back", "console_num_images"):
        value = getattr(c, name)
        if value is not None and value != type(c).model_fields[name].default:
            cmd += [f"--{name}", str(value)]
    if c.disable_cudnn_backend:
        cmd.append("--disable_cudnn_backend")
    cmd += _split_cli_args(c.cache_latents_extra_args)
    return cmd


def _build_h3_cache_text_cmd(config: ProjectConfig) -> list[str]:
    from ..command_builder import _find_script

    toml_path = export_h3_cache_dataset_toml(config)
    c = config.caching
    identity = _h3_cache_identity(c, building_cache=True)
    cmd = [
        sys.executable,
        "-u",
        _find_script("minimax_h3_cache_text_encoder_outputs.py"),
        "--dataset_config",
        str(toml_path),
        "--text_encoder",
        c.h3_text_encoder,
        "--task",
        identity.task,
        "--text_encoder_dtype",
        c.h3_text_encoder_dtype,
    ]
    if c.h3_tokenizer.strip():
        cmd += ["--tokenizer", c.h3_tokenizer]
    if c.h3_text_encoder_quantization != "none":
        cmd += ["--text_encoder_quantization", c.h3_text_encoder_quantization]
    if c.h3_text_encoder_blocks_to_stream:
        cmd += ["--h3_text_encoder_blocks_to_stream", str(c.h3_text_encoder_blocks_to_stream)]
    if c.h3_nvfp4_scaled_mm:
        cmd.append("--h3_nvfp4_scaled_mm")
    if c.h3_one_frame:
        cmd.append("--one_frame")
    if c.h3_image_mode != "none":
        cmd += ["--h3_image_mode", c.h3_image_mode]
    if c.h3_image_frame_count is not None:
        cmd += ["--h3_image_frame_count", str(c.h3_image_frame_count)]
    if pixels := identity.h3_text_visual_max_pixels:
        cmd += ["--h3_text_visual_max_pixels", str(pixels)]
    if tokens := identity.h3_text_visual_max_tokens:
        cmd += ["--h3_text_visual_max_tokens", str(tokens)]
    if identity.cache_guidance_empty:
        cmd.append("--cache_guidance_empty")
    if c.h3_dop_trigger and c.h3_dop_caption_mode == "bare":
        cmd += ["--h3_dop_trigger", c.h3_dop_trigger, "--h3_dop_caption_mode", "bare"]
    elif c.h3_dop_trigger and c.h3_dop_class_prompt:
        cmd += ["--h3_dop_trigger", c.h3_dop_trigger, "--h3_dop_class_prompt", c.h3_dop_class_prompt]
    if c.h3_teacher_conditions:
        cmd += ["--teacher_conditions", c.h3_teacher_conditions]
    if identity.h3_reference_route != "dual":
        cmd += ["--h3_reference_route", identity.h3_reference_route]
    if identity.h3_max_caption_tokens:
        cmd += ["--h3_max_caption_tokens", str(identity.h3_max_caption_tokens)]
    if c.h3_keyframe_visuals:
        cmd += ["--h3_keyframe_visuals", c.h3_keyframe_visuals]
    if c.h3_qwen_control_dropout:
        cmd.append("--h3_qwen_control_dropout")
    if identity.reference_video_fps:
        cmd += ["--reference_video_fps", str(identity.reference_video_fps)]
    _h3_cache_common_args(cmd, c)
    cmd += _split_cli_args(c.cache_text_extra_args)
    return cmd


def _append_ref_compression(cmd: list[str], settings) -> None:
    for name, default in (
        ("h3_ref_visual_token_compress_mode", "merge"),
        ("h3_ref_visual_token_keep_ratio", 1.0),
        ("h3_ref_qwen_visual_keep_ratio", None),
        ("h3_ref_vae_visual_keep_ratio", None),
    ):
        value = getattr(settings, name)
        if value != default:
            cmd += [f"--{name}", str(value)]


def _build_h3_inference_cmd(config: ProjectConfig) -> list[str]:
    from musubi_tuner.gui_dashboard.h3_inference_args import h3_inference_output_mode

    from ..command_builder import _find_script

    s = config.inference
    c = config.caching
    output_dir = Path(s.output_dir or "output")
    output_name = s.output_name or "h3_sample"
    output_path = output_dir / output_name
    extra_args = _split_cli_args(s.extra_args)
    frame_count = 1 if s.h3_one_frame else s.h3_frame_count
    batch_mode, image_mode = h3_inference_output_mode(s.prompt, s.from_file, frame_count, s.h3_image_mode, extra_args)
    if batch_mode:
        output_path = output_dir
    elif image_mode:
        if output_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            output_path = output_path.with_suffix(".png")
    elif output_path.suffix.lower() not in {".mp4", ".mov", ".webm"}:
        output_path = output_path.with_suffix(".mp4")
    cmd = [
        sys.executable,
        "-u",
        _find_script("minimax_h3_generate_video.py"),
        "--model",
        s.h3_model,
        "--output",
        str(output_path),
        "--ratio",
        s.h3_ratio,
    ]
    if s.prompt:
        cmd += ["--prompt", s.prompt]
    _append_ref_compression(cmd, s)
    if s.from_file:
        cmd += ["--from_file", s.from_file]
    for field, flag in (
        ("h3_sampler", "--sampler"),
        ("h3_base_schedule", "--base_schedule"),
        ("h3_sde_eta", "--sde_eta"),
        ("h3_video_shift", "--video_shift"),
        ("h3_audio_shift", "--audio_shift"),
        ("h3_res_c2", "--res_c2"),
        ("h3_target_noise_coupling", "--h3_target_noise_coupling"),
        ("h3_reference_route", "--h3_reference_route"),
        ("h3_learned_context_composition", "--h3_learned_context_composition"),
    ):
        value = getattr(s, field)
        if value is not None:
            cmd += [flag, str(value)]
    if s.h3_one_frame:
        cmd += ["--frame_count", "1"]
        cmd.append("--one_frame")
        if s.h3_one_frame_options.strip():
            cmd.append(s.h3_one_frame_options.strip())
        for path in (line.strip() for line in s.h3_condition_images.splitlines() if line.strip()):
            cmd += ["--condition_image", path]
    else:
        cmd += ["--duration", str(s.h3_duration)]
        if s.h3_frame_count is not None:
            cmd += ["--frame_count", str(s.h3_frame_count)]
    for flag, value in (
        ("--text_encoder", s.h3_text_encoder or c.h3_text_encoder),
        ("--tokenizer", s.h3_tokenizer if s.h3_tokenizer.strip() else c.h3_tokenizer),
        ("--vae", s.h3_video_vae or c.h3_video_vae),
        ("--audio_vae", s.h3_audio_vae or c.h3_audio_vae),
    ):
        if value and (flag != "--tokenizer" or value.strip()):
            cmd += [flag, value]
    text_encoder_quantization, text_encoder_blocks_to_stream, nvfp4_scaled_mm = s.effective_h3_text_encoder_settings(c)
    if text_encoder_quantization != "none" or s.h3_text_encoder_quantization_inherit is False:
        cmd += ["--text_encoder_quantization", text_encoder_quantization]
    if text_encoder_blocks_to_stream or s.h3_text_encoder_blocks_to_stream_inherit is False:
        cmd += ["--h3_text_encoder_blocks_to_stream", str(text_encoder_blocks_to_stream)]
    if nvfp4_scaled_mm:
        cmd.append("--h3_nvfp4_scaled_mm")
    if s.h3_image_mode != "none":
        cmd += ["--h3_image_mode", s.h3_image_mode]
        cmd += ["--h3_image_frame_count", str(s.h3_image_frame_count)]
        if s.h3_select_frame:
            cmd += ["--h3_select_frame", str(s.h3_select_frame)]
    pixels = s.h3_text_visual_max_pixels
    if pixels is None:
        pixels = _h3_cache_identity(c).h3_text_visual_max_pixels
    if pixels or s.h3_text_visual_max_pixels is not None:
        cmd += ["--h3_text_visual_max_pixels", str(pixels)]
    tokens = s.h3_text_visual_max_tokens
    if tokens is None:
        tokens = _h3_cache_identity(c).h3_text_visual_max_tokens
    if tokens or s.h3_text_visual_max_tokens is not None:
        cmd += ["--h3_text_visual_max_tokens", str(tokens)]
    weights = _split_cli_args(s.lora_weight)
    multipliers = s.lora_multiplier if isinstance(s.lora_multiplier, list) else [s.lora_multiplier]
    for index, weight in enumerate(weights):
        cmd += ["--lora_weight", weight]
        # As in H3 integration, a legacy scalar affects only the first adapter.
        cmd += ["--lora_multiplier", str(multipliers[index] if index < len(multipliers) else 1.0)]
    if s.h3_latent_upscaler and s.h3_latent_upscale_scale > 1.0:
        cmd += ["--latent_upscaler", s.h3_latent_upscaler]
        cmd += ["--latent_upscale_scale", str(s.h3_latent_upscale_scale)]
    if s.h3_first_pass_scale:
        cmd += ["--first_pass_scale", str(s.h3_first_pass_scale)]
        if s.h3_first_pass_steps:
            cmd += ["--first_pass_steps", str(s.h3_first_pass_steps)]
        cmd += ["--second_pass_strength", str(s.h3_second_pass_strength)]
        if s.h3_first_pass_lora:
            cmd.append("--first_pass_lora")
    if s.device:
        cmd += ["--device", s.device]
    if s.seed is not None:
        cmd += ["--seed", str(s.seed)]
    if s.sample_steps is not None:
        cmd += ["--steps", str(s.sample_steps)]
    if s.height is not None:
        cmd += ["--height", str(s.height)]
    if s.width is not None:
        cmd += ["--width", str(s.width)]
    if s.h3_first_frame:
        cmd += ["--first_frame", s.h3_first_frame]
    if s.h3_last_frame:
        cmd += ["--last_frame", s.h3_last_frame]
    for keyframe in _split_cli_args(s.h3_keyframes):
        cmd += ["--keyframe", keyframe]
    for flag, raw in (
        ("--reference_image", s.h3_reference_image),
        ("--reference_video", s.h3_reference_video),
        ("--reference_audio", s.h3_reference_audio),
    ):
        for path in _split_cli_args(raw):
            cmd += [flag, path]
    for flag, raw in (
        ("--guide_image", s.h3_guide_images),
        ("--guide_video", s.h3_guide_videos),
        ("--guide_audio", s.h3_guide_audios),
    ):
        for guide in _split_cli_args(raw):
            cmd += [flag, guide]
    if s.h3_reference_image_short_edge != 2048:
        cmd += ["--reference_image_short_edge", str(s.h3_reference_image_short_edge)]
    if s.h3_reference_image_size_mode != "short_edge":
        cmd += ["--reference_image_size_mode", s.h3_reference_image_size_mode]
    if s.h3_reference_image_max_pixels:
        cmd += ["--reference_image_max_pixels", str(s.h3_reference_image_max_pixels)]
    if s.h3_reference_video_short_edge != 768:
        cmd += ["--reference_video_short_edge", str(s.h3_reference_video_short_edge)]
    if s.h3_reference_video_max_pixels != 768 * 1344:
        cmd += ["--reference_video_max_pixels", str(s.h3_reference_video_max_pixels)]
    if s.h3_reference_video_fps:
        cmd += ["--reference_video_fps", str(s.h3_reference_video_fps)]
    if s.h3_reference_video_stride_rope:
        cmd.append("--h3_reference_video_stride_rope")
    if s.h3_dtype != "bfloat16":
        cmd += ["--dtype", s.h3_dtype]
    if s.fp8_base:
        cmd.append("--fp8_base")
    if s.h3_int8_convrot_base:
        cmd.append("--int8_convrot_base")
    if s.h3_blocks_to_swap:
        cmd += ["--blocks_to_swap", str(s.h3_blocks_to_swap)]
    if s.h3_block_swap_h2d_only:
        cmd.append("--block_swap_h2d_only")
    if s.h3_block_swap_ring_size != 2:
        cmd += ["--block_swap_ring_size", str(s.h3_block_swap_ring_size)]
    if s.h3_block_swap_granularity != "block":
        cmd += ["--block_swap_granularity", s.h3_block_swap_granularity]
    if s.h3_use_pinned_memory_for_block_swap:
        cmd.append("--use_pinned_memory_for_block_swap")
    if s.h3_compile:
        cmd.append("--compile")
        if s.h3_compile_backend != "inductor":
            cmd += ["--compile_backend", s.h3_compile_backend]
        if s.h3_compile_mode != "max-autotune-no-cudagraphs":
            cmd += ["--compile_mode", s.h3_compile_mode]
        if s.h3_compile_dynamic:
            cmd += ["--compile_dynamic", s.h3_compile_dynamic]
        if s.h3_compile_fullgraph:
            cmd.append("--compile_fullgraph")
        if s.h3_compile_cache_size_limit is not None:
            cmd += ["--compile_cache_size_limit", str(s.h3_compile_cache_size_limit)]
        if s.h3_compile_auto_cache_size_limit:
            cmd.append("--compile_auto_cache_size_limit")
        if s.h3_compile_fallback_to_eager:
            cmd.append("--compile_fallback_to_eager")
        if s.h3_inductor_config:
            cmd += ["--inductor_config", *_split_cli_args(s.h3_inductor_config)]
    if s.h3_fused_qk_norm_rope:
        cmd.append("--h3_fused_qk_norm_rope")
    for context in _split_cli_args(s.h3_learned_contexts):
        cmd += ["--h3_learned_context", context]
    for multiplier in _split_cli_args(s.h3_learned_context_multipliers):
        cmd += ["--h3_learned_context_multiplier", multiplier]
    if s.h3_null_guidance_scale:
        cmd += ["--h3_null_guidance_scale", str(s.h3_null_guidance_scale)]
    if s.h3_inspect:
        cmd.append("--inspect")
    cmd += extra_args
    return cmd


def _h3_generated_input_path(config: ProjectConfig, filename: str, protected: list[str | None]) -> Path:
    project_dir = Path(config.project_dir or ".")
    protected_paths = {(Path(raw) if Path(raw).is_absolute() else project_dir / raw).resolve() for raw in protected if raw}
    candidate = project_dir / filename
    if candidate.resolve() in protected_paths:
        candidate = project_dir / ".private" / "tmp" / "h3-dashboard-generated" / filename
        index = 1
        while candidate.resolve() in protected_paths:
            path = Path(filename)
            candidate = project_dir / ".private" / "tmp" / "h3-dashboard-generated" / f"{path.stem}-{index}{path.suffix}"
            index += 1
    return candidate


def _h3_training_input_sources(config: ProjectConfig, method: str):
    t = config.training
    if t.dataset_manifest.strip():
        raise ValueError("MiniMax H3 does not support dataset manifests; use a dataset config instead.")
    extra_args = _split_cli_args(t.extra_args)
    extra = None
    parse_error = None
    if extra_args:
        from musubi_tuner.gui_dashboard.h3_training_args import parse_h3_training_args

        if any(token.partition("=")[0] == "--dataset_manifest" for token in extra_args):
            raise ValueError("MiniMax H3 does not support dataset manifests; use a dataset config instead.")
        parse_argv = ["--slider_config", "slider.toml", *extra_args] if method == "slider" else extra_args
        extra, parse_error = parse_h3_training_args(parse_argv, method=method)
    extra_dataset = str(extra.dataset_config) if extra is not None and extra.dataset_config is not None else None
    extra_validation = (
        str(extra.validation_dataset_config) if extra is not None and extra.validation_dataset_config is not None else None
    )
    extra_sample = str(extra.sample_prompts) if extra is not None and extra.sample_prompts is not None else None
    extra_config = extra.config_file if extra is not None else None
    extra_slider = str(extra.slider_config) if extra is not None and method == "slider" and extra.slider_config else None
    protected = [
        t.dataset_config,
        t.validation_dataset_config,
        t.sample_prompts,
        t.config_file,
        extra_dataset,
        extra_validation,
        extra_sample,
        extra_config,
        extra_slider,
    ]
    for raw_config in (t.config_file, extra_config):
        if raw_config and not raw_config.endswith(".toml"):
            protected.append(raw_config + ".toml")
    config_values = None
    config_error = None
    config_file = extra_config if extra_config is not None else t.config_file
    if config_file:
        from musubi_tuner.gui_dashboard.h3_training_args import read_h3_training_config

        config_values, config_error = read_h3_training_config(config_file, config.project_dir)
        if config_values:
            protected.extend(
                value
                for key in ("dataset_config", "validation_dataset_config", "sample_prompts", "slider_config")
                if isinstance((value := config_values.get(key)), str) and value
            )
    return extra_args, extra, protected, config_values, parse_error or config_error


def _append_sample_worker(cmd, t):
    for name in ("h3_async_sample_vae_device", "h3_sample_vae_queue_dir"):
        value = getattr(t, name).strip()
        if value:
            cmd.extend([f"--{name}", value])


def _build_h3_training_cmd(config: ProjectConfig, *, prepare_files: bool = True, method: str | None = None) -> list[str]:
    from ..command_builder import _find_script, export_h3_training_dataset_toml

    t = config.training
    c = config.caching
    method = method or t.h3_training_type
    learned_context = method == "learned_context"
    extra_args, extra, protected, config_values, source_error = _h3_training_input_sources(config, method)
    # Keep an invalid command previewable without writing while selected input paths are unknown.
    prepare_files = prepare_files and not source_error
    extra_dataset = str(extra.dataset_config) if extra is not None and extra.dataset_config is not None else None
    extra_validation = (
        str(extra.validation_dataset_config) if extra is not None and extra.validation_dataset_config is not None else None
    )
    extra_sample = str(extra.sample_prompts) if extra is not None and extra.sample_prompts is not None else None
    if t.dataset_config or extra_dataset:
        toml_path = Path(t.dataset_config or extra_dataset)
    elif config_values and config_values.get("dataset_config") and not config.dataset.datasets:
        toml_path = None
    else:
        toml_path = _h3_generated_input_path(config, "h3_training_dataset_config.toml", protected)
        if prepare_files:
            toml_path = export_h3_training_dataset_toml(config, output_path=toml_path)
    if extra_sample is not None:
        sample_prompts = t.sample_prompts or extra_sample
    else:
        sample_path = _h3_generated_input_path(config, "sample_prompts.generated.txt", protected)
        sample_prompts = _effective_training_sample_prompts(config, prepare_file=prepare_files, output_path=sample_path)
    cmd = _accelerate_launch_prefix("bf16", t.accelerate_extra_args)
    cmd.append(_find_script("minimax_h3_train_learned_context.py" if learned_context else "minimax_h3_train_network.py"))
    cmd += ["--dit", t.h3_model]
    if t.config_file:
        cmd += ["--config_file", t.config_file]
    if toml_path is not None:
        cmd += ["--dataset_config", str(toml_path)]
    if learned_context:
        if t.h3_learned_context_init_prompt:
            cmd += ["--h3_learned_context_init_prompt", t.h3_learned_context_init_prompt]
            cmd += ["--text_encoder", c.h3_text_encoder]
            if c.h3_tokenizer.strip():
                cmd += ["--tokenizer", c.h3_tokenizer]
            if c.h3_text_encoder_quantization != "none":
                cmd += ["--text_encoder_quantization", c.h3_text_encoder_quantization]
            if c.h3_text_encoder_blocks_to_stream:
                cmd += ["--h3_text_encoder_blocks_to_stream", str(c.h3_text_encoder_blocks_to_stream)]
            if c.h3_nvfp4_scaled_mm:
                cmd.append("--h3_nvfp4_scaled_mm")
        if t.h3_learned_context_init:
            cmd += ["--h3_learned_context_init", t.h3_learned_context_init]
        if t.h3_learned_context_composition != "prepend":
            cmd += ["--h3_learned_context_composition", t.h3_learned_context_composition]
    else:
        cmd += ["--network_module", "networks.lora_minimax_h3"]
        if t.network_dim is not None:
            cmd += ["--network_dim", str(t.network_dim)]
        if t.network_alpha != 1:
            cmd += ["--network_alpha", str(t.network_alpha)]
    if t.flash4:
        cmd.append("--flash4")
    elif t.flash3:
        cmd.append("--flash3")
    elif t.flash_attn:
        cmd.append("--flash_attn")
    else:
        cmd.append("--sdpa")
    if t.fp8_base or t.fp8_scaled:
        cmd.append("--fp8_base")
        if t.h3_fp8_quantization_mode != "block":
            cmd += ["--h3_fp8_quantization_mode", t.h3_fp8_quantization_mode]
    if t.int8_convrot_base:
        cmd.append("--int8_convrot_base")
    if t.h3_convrot_int8:
        cmd.append("--h3_convrot_int8")
    if t.h3_convrot_int8 or t.int8_convrot_base:
        if t.h3_convrot_int8_fwd != "int8":
            cmd += ["--h3_convrot_int8_fwd", t.h3_convrot_int8_fwd]
        if t.h3_convrot_int8_bwd != "bf16":
            cmd += ["--h3_convrot_int8_bwd", t.h3_convrot_int8_bwd]
        if t.h3_convrot_int8_lora_fused:
            cmd.append("--h3_convrot_int8_lora_fused")
    if t.h3_lora_fused_bf16:
        cmd.append("--h3_lora_fused_bf16")
    if t.h3_lora_triton_up_add:
        cmd.append("--h3_lora_triton_up_add")
    if t.h3_lora_owned_2d:
        cmd.append("--h3_lora_owned_2d")
    if t.h3_adaln_rank is not None and not t.int8_convrot_base:
        cmd += ["--h3_adaln_rank", str(t.h3_adaln_rank)]
    for field in ("h3_fused_qk_norm_rope", "h3_fused_indexed_adaln", "h3_fused_swiglu"):
        value = getattr(t, field)
        if value is not None:
            cmd.append(f"--{field}" if value else f"--no_{field}")
    if t.h3_attn_auto_dispatch:
        cmd.append("--h3_attn_auto_dispatch")
    if t.h3_attn_autotune:
        cmd.append("--h3_attn_autotune")
    if t.h3_int8_attention != "off":
        cmd += ["--h3_int8_attention", t.h3_int8_attention]
    if t.h3_attention_kernel != "default":
        cmd += ["--h3_attention_kernel", t.h3_attention_kernel]
    if t.h3_lora_token_refiner:
        cmd.append("--h3_lora_token_refiner")
    if t.h3_training_mode != "fl2va":
        cmd += ["--h3_training_mode", t.h3_training_mode]
    if t.h3_one_frame:
        cmd.append("--one_frame")
    cmd += ["--h3_loss_balance", t.h3_loss_balance]
    if t.h3_video_loss_weight != 1.0:
        cmd += ["--h3_video_loss_weight", str(t.h3_video_loss_weight)]
    if t.h3_audio_loss_weight != 1.0:
        cmd += ["--h3_audio_loss_weight", str(t.h3_audio_loss_weight)]
    cmd += ["--h3_spatial_density_jitter", str(t.h3_spatial_density_jitter)]
    if t.h3_shift_video != 12.0:
        cmd += ["--h3_shift_video", str(t.h3_shift_video)]
    if t.h3_shift_audio != 3.0:
        cmd += ["--h3_shift_audio", str(t.h3_shift_audio)]
    if t.h3_sigma_sqrt_max_weight != 10.0:
        cmd += ["--h3_sigma_sqrt_max_weight", str(t.h3_sigma_sqrt_max_weight)]
    if t.h3_frame_sigma_jitter:
        cmd += ["--h3_frame_sigma_jitter", str(t.h3_frame_sigma_jitter)]
    if t.h3_timestep_focus_probability:
        cmd += [
            "--h3_timestep_focus_min",
            str(t.h3_timestep_focus_min),
            "--h3_timestep_focus_max",
            str(t.h3_timestep_focus_max),
            "--h3_timestep_focus_probability",
            str(t.h3_timestep_focus_probability),
        ]
    if t.h3_caption_dropout_rate and not learned_context:
        cmd += ["--h3_caption_dropout_rate", str(t.h3_caption_dropout_rate)]
    if t.h3_observed_modality:
        cmd += ["--h3_observed_modality", t.h3_observed_modality]
    if t.h3_image_flow_shift is not None:
        cmd += ["--h3_image_flow_shift", str(t.h3_image_flow_shift)]
    if t.h3_extension_video_frames:
        cmd += ["--h3_extension_video_frames", str(t.h3_extension_video_frames)]
    if t.h3_extension_audio_latents:
        cmd += ["--h3_extension_audio_latents", str(t.h3_extension_audio_latents)]
    if t.h3_extension_route != "condition_rows":
        cmd += ["--h3_extension_route", t.h3_extension_route]
    if (t.h3_extension_video_frames or t.h3_extension_audio_latents) and t.h3_extension_probability != 1.0:
        cmd += ["--h3_extension_probability", str(t.h3_extension_probability)]
    if t.h3_keyframe_anchors:
        cmd += ["--h3_keyframe_anchors", t.h3_keyframe_anchors]
    if t.h3_keyframe_random_count:
        cmd += ["--h3_keyframe_random_count", str(t.h3_keyframe_random_count)]
    if t.h3_guide_specs:
        cmd += ["--h3_guide_specs", t.h3_guide_specs]
    if t.reference_image_short_edge != 2048:
        cmd += ["--reference_image_short_edge", str(t.reference_image_short_edge)]
    if t.reference_image_size_mode != "short_edge":
        cmd += ["--reference_image_size_mode", t.reference_image_size_mode]
    if t.reference_image_max_pixels:
        cmd += ["--reference_image_max_pixels", str(t.reference_image_max_pixels)]
    if t.reference_video_short_edge != 768:
        cmd += ["--reference_video_short_edge", str(t.reference_video_short_edge)]
    if t.reference_video_max_pixels != 768 * 1344:
        cmd += ["--reference_video_max_pixels", str(t.reference_video_max_pixels)]
    if t.reference_video_fps:
        cmd += ["--reference_video_fps", str(t.reference_video_fps)]
    if t.h3_reference_video_stride_rope:
        cmd.append("--h3_reference_video_stride_rope")
    if t.h3_mask_mode != "off" or t.h3_mask_audio:
        if t.h3_mask_mode != "off":
            cmd += ["--h3_mask_mode", t.h3_mask_mode]
        if t.h3_mask_audio:
            cmd.append("--h3_mask_audio")
        if t.h3_mask_probability != 1.0:
            cmd += ["--h3_mask_probability", str(t.h3_mask_probability)]
        if t.h3_mask_min_fraction != 0.25:
            cmd += ["--h3_mask_min_fraction", str(t.h3_mask_min_fraction)]
        if t.h3_mask_max_fraction != 0.75:
            cmd += ["--h3_mask_max_fraction", str(t.h3_mask_max_fraction)]
    if t.crepa:
        crepa_args: list[str] = []
        _append_key_value_args(crepa_args, t.crepa_args)
        if t.crepa_mode != "backbone":
            crepa_args.append(f"mode={t.crepa_mode}")
        if t.crepa_student_block_idx != 16:
            crepa_args.append(f"student_block={t.crepa_student_block_idx}")
        if t.crepa_mode == "backbone" and t.h3_crepa_teacher_block_idx != 33:
            crepa_args.append(f"teacher_block={t.h3_crepa_teacher_block_idx}")
        if t.crepa_mode == "dino" and t.crepa_dino_model != "dinov2_vitb14":
            crepa_args.append(f"dino_model={t.crepa_dino_model}")
        # H3's native CREPA default is 0.05 while the shared dashboard field
        # historically defaulted to 0.1. Always pass the visible value.
        crepa_args.append(f"weight={t.crepa_lambda}")
        cmd.append("--crepa")
        cmd += crepa_args
    # The range replaces the point value rather than complementing it, so the
    # trainer rejects both at once; emit whichever one the project carries.
    if not learned_context and (t.h3_guidance_scale_range or t.h3_guidance_distillation_scale is not None):
        if t.h3_guidance_scale_range:
            cmd += ["--h3_guidance_scale_range", str(t.h3_guidance_scale_range)]
        else:
            cmd += ["--h3_guidance_distillation_scale", str(t.h3_guidance_distillation_scale)]
        if t.h3_guidance_distillation_probability != 1.0:
            cmd += ["--h3_guidance_distillation_probability", str(t.h3_guidance_distillation_probability)]
        if t.h3_guidance_loss_form != "normalized":
            cmd += ["--h3_guidance_loss_form", t.h3_guidance_loss_form]
        if t.h3_guidance_loss_schedule != "sigma":
            cmd += ["--h3_guidance_loss_schedule", t.h3_guidance_loss_schedule]
        if t.h3_guidance_null_source != "live":
            cmd += ["--h3_guidance_null_source", t.h3_guidance_null_source]
        if t.h3_guidance_cfg_zero:
            cmd.append("--h3_guidance_cfg_zero")
    if not learned_context and t.h3_base_preservation_loss_weight > 0:
        cmd += ["--h3_base_preservation_loss_weight", str(t.h3_base_preservation_loss_weight)]
        if t.h3_base_preservation_probability != 1.0:
            cmd += ["--h3_base_preservation_probability", str(t.h3_base_preservation_probability)]
    if not learned_context:
        for flag, value, default in (
            ("--h3_field_preservation_weight", t.h3_field_preservation_weight, 0.0),
            ("--h3_field_preservation_steps", t.h3_field_preservation_steps, 0),
            ("--h3_projection_scale", t.h3_projection_scale, None),
            ("--h3_repair_reference", t.h3_repair_reference, None),
            ("--h3_repair_scale", t.h3_repair_scale, None),
            ("--h3_repair_reference_weight", t.h3_repair_reference_weight, 0.0),
            ("--h3_repair_null_anchor_weight", t.h3_repair_null_anchor_weight, 0.0),
            ("--h3_repair_preservation_probability", t.h3_repair_preservation_probability, 0.0),
            ("--h3_repair_caption_anchors", t.h3_repair_caption_anchors, 4),
            ("--h3_repair_caption_probability", t.h3_repair_caption_probability, 1.0),
            ("--h3_repair_sigma_weight", t.h3_repair_sigma_weight, None),
            ("--h3_repair_target_multiplier", t.h3_repair_target_multiplier, None),
            ("--h3_reamplify_scale", t.h3_reamplify_scale, None),
            ("--h3_reamplify_after", t.h3_reamplify_after, 0),
            ("--h3_reamplify_probability", t.h3_reamplify_probability, 1.0),
        ):
            if value != default:
                cmd += [flag, str(value)]
    # The trigger-free presentation is shared: DOP and two-teacher distillation both
    # read it, so the caption arguments are emitted whenever either one is on.
    if not learned_context and (t.h3_dop_loss_weight > 0 or t.h3_two_teacher_loss_weight > 0):
        cmd += ["--h3_dop_trigger", t.h3_dop_trigger]
        if t.h3_dop_caption_mode == "bare":
            cmd += ["--h3_dop_caption_mode", "bare"]
        else:
            cmd += ["--h3_dop_class_prompt", t.h3_dop_class_prompt]
    if not learned_context and t.h3_dop_loss_weight > 0:
        cmd += ["--h3_dop_loss_weight", str(t.h3_dop_loss_weight)]
        if t.h3_dop_probability != 1.0:
            cmd += ["--h3_dop_probability", str(t.h3_dop_probability)]
        if t.h3_dop_sigma_min != 0.0:
            cmd += ["--h3_dop_sigma_min", str(t.h3_dop_sigma_min)]
    if not learned_context and t.h3_two_teacher_loss_weight > 0:
        # The curriculum takes the teacher from this run, so it is the one form
        # that carries no --h3_two_teacher_weights.
        if t.h3_two_teacher_snapshot_step:
            cmd += ["--h3_two_teacher_snapshot_step", str(t.h3_two_teacher_snapshot_step)]
        else:
            cmd += ["--h3_two_teacher_weights", t.h3_two_teacher_weights]
        cmd += ["--h3_two_teacher_loss_weight", str(t.h3_two_teacher_loss_weight)]
        for flag, value, default in (
            ("--h3_two_teacher_multiplier", t.h3_two_teacher_multiplier, 1.0),
            ("--h3_two_teacher_bare_weight", t.h3_two_teacher_bare_weight, 1.0),
            ("--h3_two_teacher_data_weight", t.h3_two_teacher_data_weight, 0.0),
            ("--h3_two_teacher_sigma_min", t.h3_two_teacher_sigma_min, 0.0),
        ):
            if value != default:
                cmd += [flag, str(value)]
    if t.h3_fuse_frozen_teachers:
        cmd.append("--h3_fuse_frozen_teachers")
    if t.h3_overlay_weights:
        cmd += ["--h3_overlay_weights", t.h3_overlay_weights]
        if t.h3_overlay_weights_multiplier != 1.0:
            cmd += ["--h3_overlay_weights_multiplier", str(t.h3_overlay_weights_multiplier)]
        if t.h3_overlay_training_only:
            cmd.append("--h3_overlay_training_only")
            if t.h3_validate_without_overlay:
                cmd.append("--h3_validate_without_overlay")
    if not learned_context:
        for flag, value, default in (
            ("--h3_rollout_inactive_supervision", t.h3_rollout_inactive_supervision, "off"),
            ("--h3_rollout_inactive_weight", t.h3_rollout_inactive_weight, 1.0),
            ("--h3_rollout_inactive_probability", t.h3_rollout_inactive_probability, 1.0),
            ("--h3_teacher_ema_decay", t.h3_teacher_ema_decay, 0.0),
            ("--h3_rollout_teacher_match_sigma_max", t.h3_rollout_teacher_match_sigma_max, 0.75),
            ("--h3_rollout_teacher_match_dc_weight", t.h3_rollout_teacher_match_dc_weight, 1.0),
            ("--h3_rollout_teacher_match_mag_weight", t.h3_rollout_teacher_match_mag_weight, 1.0),
            (
                "--h3_rollout_teacher_match_preservation_weight",
                t.h3_rollout_teacher_match_preservation_weight,
                1.0,
            ),
        ):
            if value != default:
                cmd += [flag, str(value)]
        if t.h3_base_weights_runtime_attach:
            cmd.append("--h3_base_weights_runtime_attach")
        for flag, value, default in (
            ("--h3_sparse_router", t.h3_sparse_router, None),
            ("--h3_sparse_exact_blocks", t.h3_sparse_exact_blocks, 64),
            ("--h3_sparse_temporal_radius", t.h3_sparse_temporal_radius, 2),
            ("--h3_sparse_data_path", t.h3_sparse_data_path, "packed"),
            ("--h3_sparse_teacher_loss_weight", t.h3_sparse_teacher_loss_weight, 0.0),
            ("--h3_sparse_teacher_budgets", t.h3_sparse_teacher_budgets, ""),
            ("--h3_sparse_teacher_budget_offset", t.h3_sparse_teacher_budget_offset, 0),
        ):
            if value != default:
                cmd += [flag, str(value)]
        if t.h3_sparse_teacher_only:
            cmd.append("--h3_sparse_teacher_only")
        if t.h3_sparse_teacher_eval_only:
            cmd.append("--h3_sparse_teacher_eval_only")
    if t.network_weights and not learned_context:
        cmd += ["--network_weights", t.network_weights]
    if t.dim_from_weights and not learned_context:
        cmd.append("--dim_from_weights")
    if t.network_dropout is not None and not learned_context:
        cmd += ["--network_dropout", str(t.network_dropout)]
    if t.scale_weight_norms is not None and not learned_context:
        cmd += ["--scale_weight_norms", str(t.scale_weight_norms)]
    if not learned_context:
        network_args = _split_cli_args(t.network_args)
        if t.rank_dropout is not None:
            network_args.append(f"rank_dropout={t.rank_dropout}")
        if t.module_dropout is not None:
            network_args.append(f"module_dropout={t.module_dropout}")
        if network_args:
            cmd += ["--network_args", *network_args]
    learning_rate = t.h3_learned_context_learning_rate if learned_context else t.learning_rate
    if learning_rate is not None:
        cmd += ["--learning_rate", str(learning_rate)]
    if t.optimizer_type:
        cmd += ["--optimizer_type", t.optimizer_type]
    if t.h3_fused_backward_pass:
        cmd.append("--fused_backward_pass")
    if t.h3_adafactor_triton:
        cmd.append("--adafactor_triton")
    if t.optimizer_args:
        cmd += ["--optimizer_args", *_split_cli_args(t.optimizer_args)]
    cmd += ["--lr_scheduler", t.lr_scheduler]
    if t.lr_warmup_steps:
        cmd += ["--lr_warmup_steps", str(t.lr_warmup_steps)]
    if t.lr_decay_steps:
        cmd += ["--lr_decay_steps", str(t.lr_decay_steps)]
    if t.lr_scheduler_num_cycles not in (None, 1):
        cmd += ["--lr_scheduler_num_cycles", str(t.lr_scheduler_num_cycles)]
    if t.lr_scheduler_power not in (None, 1.0):
        cmd += ["--lr_scheduler_power", str(t.lr_scheduler_power)]
    if t.lr_scheduler_min_lr_ratio is not None:
        cmd += ["--lr_scheduler_min_lr_ratio", str(t.lr_scheduler_min_lr_ratio)]
    if t.lr_scheduler_timescale is not None:
        cmd += ["--lr_scheduler_timescale", str(t.lr_scheduler_timescale)]
    if t.lr_scheduler_type:
        cmd += ["--lr_scheduler_type", t.lr_scheduler_type]
    if t.lr_scheduler_args:
        cmd += ["--lr_scheduler_args", *_split_cli_args(t.lr_scheduler_args)]
    cmd += ["--gradient_accumulation_steps", str(t.gradient_accumulation_steps)]
    cmd += ["--max_grad_norm", str(t.max_grad_norm)]
    cmd += ["--timestep_sampling", t.h3_timestep_sampling]
    if t.sigmoid_scale not in (None, 1.0):
        cmd += ["--sigmoid_scale", str(t.sigmoid_scale)]
    if t.weighting_scheme != "none":
        cmd += ["--weighting_scheme", t.weighting_scheme]
    if t.logit_mean not in (None, 0.0):
        cmd += ["--logit_mean", str(t.logit_mean)]
    if t.logit_std not in (None, 1.0):
        cmd += ["--logit_std", str(t.logit_std)]
    if t.mode_scale not in (None, 1.29):
        cmd += ["--mode_scale", str(t.mode_scale)]
    if t.min_timestep is not None:
        cmd += ["--min_timestep", str(int(t.min_timestep))]
    if t.max_timestep is not None:
        cmd += ["--max_timestep", str(int(t.max_timestep))]
    if t.preserve_distribution_shape:
        cmd.append("--preserve_distribution_shape")
    if t.num_timestep_buckets is not None:
        cmd += ["--num_timestep_buckets", str(t.num_timestep_buckets)]
    if t.show_timesteps:
        cmd += ["--show_timesteps", t.show_timesteps]
    if t.max_train_epochs is not None:
        cmd += ["--max_train_epochs", str(t.max_train_epochs)]
    else:
        cmd += ["--max_train_steps", str(t.max_train_steps)]
    if t.seed is not None:
        cmd += ["--seed", str(t.seed)]
    _append_dataloader_args(cmd, t)
    if t.blocks_to_swap is not None:
        cmd += ["--blocks_to_swap", str(t.blocks_to_swap)]
    if t.gradient_checkpointing or t.blockwise_checkpointing:
        cmd.append("--gradient_checkpointing")
    if t.gradient_checkpointing_cpu_offload:
        cmd.append("--gradient_checkpointing_cpu_offload")
    if t.h3_gradient_checkpointing_blocks is not None:
        cmd += ["--h3_gradient_checkpointing_blocks", str(t.h3_gradient_checkpointing_blocks)]
    if t.h3_gradient_checkpointing_swapped:
        cmd.append("--h3_gradient_checkpointing_swapped")
    if t.h3_gradient_checkpointing_cpu_offload_pin_memory:
        cmd.append("--h3_gradient_checkpointing_cpu_offload_pin_memory")
    if t.h3_reusable_activation_offload:
        cmd.append("--h3_reusable_activation_offload")
    if t.gradient_checkpointing_cpu_offload_dtype != "none":
        cmd += ["--gradient_checkpointing_cpu_offload_dtype", t.gradient_checkpointing_cpu_offload_dtype]
    if t.use_pinned_memory_for_block_swap:
        cmd.append("--use_pinned_memory_for_block_swap")
    if getattr(t, "block_swap_h2d_only", False):
        cmd.append("--block_swap_h2d_only")
    if getattr(t, "block_swap_ring_size", 2) != 2:
        cmd += ["--block_swap_ring_size", str(t.block_swap_ring_size)]
    if t.block_swap_granularity != "block":
        cmd += ["--block_swap_granularity", t.block_swap_granularity]
    if t.block_swap_pin_pool_blocks != 1:
        cmd += ["--block_swap_pin_pool_blocks", str(t.block_swap_pin_pool_blocks)]
    _append_compile_args(cmd, t)
    cmd += ["--output_dir", _effective_output_dir(t.output_dir)]
    if t.output_name:
        cmd += ["--output_name", t.output_name]
    if t.save_every_n_epochs:
        cmd += ["--save_every_n_epochs", str(t.save_every_n_epochs)]
    if t.save_every_n_steps:
        cmd += ["--save_every_n_steps", str(t.save_every_n_steps)]
    if t.save_request_file:
        cmd += ["--save_request_file", t.save_request_file]
    if t.save_and_stop_request_file:
        cmd += ["--save_and_stop_request_file", t.save_and_stop_request_file]
    if t.save_last_n_checkpoints is not None:
        cmd += ["--save_last_n_checkpoints", str(t.save_last_n_checkpoints)]
    if t.async_checkpoint_save:
        cmd.append("--async_checkpoint_save")
    if t.save_state:
        cmd.append("--save_state")
    if t.save_state_on_train_end:
        cmd.append("--save_state_on_train_end")
    if t.save_precision:
        cmd += ["--save_precision", t.save_precision]
    if t.log_grad_metrics:
        cmd.append("--log_grad_metrics")
    if t.training_comment:
        cmd += ["--training_comment", t.training_comment]
    if t.no_metadata:
        cmd.append("--no_metadata")
    if t.log_with:
        cmd += ["--log_with", t.log_with]
    if t.log_with and t.logging_dir:
        cmd += ["--logging_dir", t.logging_dir]
    if t.log_prefix:
        cmd += ["--log_prefix", t.log_prefix]
    if t.log_tracker_name:
        cmd += ["--log_tracker_name", t.log_tracker_name]
    if t.log_tracker_config:
        cmd += ["--log_tracker_config", t.log_tracker_config]
    if t.log_config:
        cmd.append("--log_config")
    if t.wandb_run_name:
        cmd += ["--wandb_run_name", t.wandb_run_name]
    if t.log_cuda_memory_every_n_steps is not None:
        cmd += ["--log_cuda_memory_every_n_steps", str(t.log_cuda_memory_every_n_steps)]
    _append_resume_args(cmd, config, t, native_autoresume=True)
    if t.sample_every_n_steps:
        cmd += ["--sample_every_n_steps", str(t.sample_every_n_steps)]
    if t.sample_every_n_epochs:
        cmd += ["--sample_every_n_epochs", str(t.sample_every_n_epochs)]
    _append_sample_worker(cmd, t)
    if sample_prompts:
        cmd += [
            "--sample_prompts",
            sample_prompts,
        ]
        if c.h3_video_vae:
            cmd += ["--vae", c.h3_video_vae]
        if c.h3_audio_vae:
            cmd += ["--audio_vae", c.h3_audio_vae]
        if "--text_encoder" not in cmd:
            cmd += ["--text_encoder", c.h3_text_encoder]
            if c.h3_tokenizer.strip():
                cmd += ["--tokenizer", c.h3_tokenizer]
            if c.h3_text_encoder_quantization != "none":
                cmd += ["--text_encoder_quantization", c.h3_text_encoder_quantization]
            if c.h3_text_encoder_blocks_to_stream:
                cmd += ["--h3_text_encoder_blocks_to_stream", str(c.h3_text_encoder_blocks_to_stream)]
            if c.h3_nvfp4_scaled_mm:
                cmd.append("--h3_nvfp4_scaled_mm")
    if t.sample_at_first:
        cmd.append("--sample_at_first")
    validation_requested = bool(
        t.validate_at_start
        or t.validate_every_n_steps
        or t.validate_every_n_epochs
        or (extra is not None and (extra.validate_at_start or extra.validate_every_n_steps or extra.validate_every_n_epochs))
    )
    validation_config = t.validation_dataset_config or extra_validation
    if not validation_config and extra_validation is None and validation_requested and config.dataset.validation_datasets:
        path = _h3_generated_input_path(config, "h3_validation_dataset_config.toml", protected)
        validation_config = str(export_h3_validation_dataset_toml(config, output_path=path) if prepare_files else path)
    if validation_config:
        cmd += ["--validation_dataset_config", validation_config]
    if t.validate_every_n_steps is not None:
        cmd += ["--validate_every_n_steps", str(t.validate_every_n_steps)]
    if t.validate_every_n_epochs is not None:
        cmd += ["--validate_every_n_epochs", str(t.validate_every_n_epochs)]
    if t.validate_at_start:
        cmd.append("--validate_at_start")
    if t.validation_seed is not None:
        cmd += ["--validation_seed", str(t.validation_seed)]
    if t.validation_timestep_bins != 4:
        cmd += ["--validation_timestep_bins", str(t.validation_timestep_bins)]
    if t.validation_min_timestep != 0:
        cmd += ["--validation_min_timestep", str(t.validation_min_timestep)]
    if t.validation_max_timestep != 1000:
        cmd += ["--validation_max_timestep", str(t.validation_max_timestep)]
    if t.max_validation_items is not None:
        cmd += ["--max_validation_items", str(t.max_validation_items)]
    if t.base_weights and not learned_context:
        cmd += ["--base_weights", *_split_cli_args(t.base_weights)]
    if t.base_weights_multiplier and not learned_context:
        cmd += ["--base_weights_multiplier", *_split_cli_args(t.base_weights_multiplier)]
    for name in (
        "resume_as_new_shard",
        "h3_batched_microbatch",
        "h3_teacher_matching",
        "h3_frozen_nvfp4",
        "h3_convrot_int8_fused_bf16_dequant",
        "h3_fp8_scaled_mm",
    ):
        if getattr(t, name):
            cmd.append(f"--{name}")
    for name, default in (
        ("h3_reference_route", None),
        ("h3_target_noise_coupling", None),
        ("h3_image_timestep_sampling", None),
        ("h3_teacher_conditions", "first,last"),
        ("h3_teacher_condition_sigma_min", 0.0),
        ("h3_teacher_condition_sigma_max", 0.75),
        ("h3_teacher_loss_mag_weight", 1.0),
        ("h3_teacher_loss_dc_weight", 1.0),
        ("h3_teacher_preservation_weight", 1.0),
        ("h3_audio_preservation_loss_weight", 0.0),
        ("h3_audio_preservation_probability", 1.0),
        ("h3_audio_preservation_frames", 56),
        ("h3_soar_weight", 0.0),
        ("h3_soar_aux_points", 1),
        ("h3_soar_rollout_steps", 20),
        ("h3_activation_offload_growth_mib", 0),
        ("h3_miowtion_predictor", None),
        ("h3_miowtion_backend", "flex"),
        ("h3_frozen_nvfp4_file", None),
        ("h3_frozen_nvfp4_compute", "bf16"),
    ):
        value = getattr(t, name)
        if name == "h3_frozen_nvfp4_file" and isinstance(value, str):
            value = value.strip()
        if value is not None and value != default and value != "":
            cmd += [f"--{name}", str(value)]
    # H3-specific advanced controls. Each field maps one-to-one to its public parser flag.
    if method == "lora":
        _append_ref_compression(cmd, t)
    h3_values = (
        (
            ("h3_lora_targets", None),
            ("h3_loss_mask_normalization", "weighted"),
            ("h3_guidance_audio_scale", None),
            ("h3_max_caption_tokens", 0),
            ("h3_qwen_control_dropout_rate", 0.0),
            ("h3_cfg_consistency_weight", 0.0),
            ("h3_cfg_consistency_probability", 1.0),
            ("h3_cfg_consistency_video_scale", ""),
            ("h3_cfg_consistency_audio_scale", ""),
            ("h3_cfg_consistency_target", "base_prompt"),
            ("h3_cfg_consistency_normalize", "inv_s"),
            ("h3_cfg_consistency_fm_weight", 1.0),
            ("h3_cfg_consistency_empty_fm_weight", 0.0),
            ("h3_attn_vid_iso_weight", 0.0),
            ("h3_attn_vid_iso_qkv_out_weights", "0.1,1.0,1.0,0.5"),
            ("h3_attn_vid_iso_blocks", "0:10"),
            ("h3_attn_vid_iso_max_tokens", 256),
            ("h3_attn_vid_iso_out_mode", "empty"),
            ("h3_attn_vid_iso_loss_mode", "mse"),
            ("h3_attn_vid_iso_empty_text_weight", 0.0),
            ("h3_token_refiner_lr_scale", 1.0),
            ("h3_lora_lr_multipliers", ""),
            ("h3_validation_rollout_probe", 0),
            ("h3_validation_rollout_stop", 0.5),
            ("h3_profile_steps", 0),
            ("h3_rollout_teacher_config", None),
            ("h3_rollout_teacher_privilege", "auto"),
            ("h3_rollout_probability", 0.5),
            ("h3_rollout_steps", 2),
            ("h3_rollout_window", 1),
            ("h3_rollout_teacher_magnitude_weight", 1.0),
            ("h3_rollout_field_floor", 0.0),
            ("h3_guidance_scale_sigma_max", 1.0),
            ("h3_validation_multipliers", ""),
            ("h3_adapter_ema_decay", 0.0),
            ("h3_term_grad_every", 0),
            ("h3_adapter_stats_every", 0),
            ("h3_validation_bare_dataset_config", None),
            ("h3_measured_variance_weighting", None),
            ("h3_measured_variance_weight_max", 4.0),
            ("h3_rollout_stop_min", 0.0),
            ("h3_rollout_prefix", "student"),
            ("h3_rollout_null_anchor_weight", 0.0),
            ("h3_rollout_field_cap", 0.0),
            ("h3_rollout_field_floor_direction", "self"),
            ("h3_rollout_field_floor_sigma_max", 1.0),
            ("h3_rollout_field_floor_sigma_min", 0.0),
            ("h3_guidance_null_anchor_weight_end", None),
            ("h3_guidance_null_anchor_weight", 0.0),
            ("h3_guidance_null_anchor_probability", 1.0),
            ("h3_guidance_null_anchor_sigma_min", 0.0),
            ("h3_compile_attention", "inline"),
            ("h3_swiglu_chunk_rows", 0),
            ("h3_checkpoint_keep", "none"),
            ("h3_attention_cache_blocks", 0),
            ("h3_linear_cache_blocks", 0),
            ("h3_linear_cache_dtype", "bf16"),
            ("h3_linear_cache_mode", "ffn_out"),
            ("h3_linear_cache_max_ram_gib", 0.0),
            ("h3_block_sparse_kv_fraction", 0.0),
            ("h3_block_sparse_threshold", 0.0),
            ("h3_block_sparse_start_block", 0),
            ("h3_block_sparse_block_shape", None),
        )
        if not learned_context
        else ()
    )
    for name, default in h3_values:
        value = getattr(t, name)
        if value is not None and value != default and value != "":
            cmd += [f"--{name}", str(value)]
    for name in (
        ()
        if learned_context
        else (
            "h3_audio_only_spatial_tokens",
            "h3_validation_field_probe",
            "h3_rollout_supervision",
            "h3_rollout_stop_shifted",
            "h3_rollout_fused_teacher",
            "h3_validate_ema",
            "h3_train_sigma_bins",
            "h3_validation_std",
            "h3_adapter_prompt_only",
            "h3_fused_trainable_adaln",
            "h3_fused_elementwise",
            "h3_null_anchor_reuse_empty",
            "h3_null_anchor_shared_draws",
            "h3_cfg_consistency_staged",
            "h3_cfg_consistency_detach_empty",
            "h3_log_step_telemetry",
            "h3_varlen_padding",
            "h3_sample_keep_dit_resident",
        )
    ):
        if getattr(t, name):
            cmd.append(f"--{name}")
    _append_metadata_and_upload(cmd, t)
    for name in (
        "cuda_allow_tf32",
        "cuda_cudnn_benchmark",
        "disable_numpy_memmap",
        "ddp_gradient_as_bucket_view",
        "ddp_static_graph",
    ):
        if getattr(t, name):
            cmd.append(f"--{name}")
    if t.ddp_timeout is not None:
        cmd += ["--ddp_timeout", str(t.ddp_timeout)]
    if t.vae_dtype:
        cmd += ["--vae_dtype", t.vae_dtype]
    if pixels := _h3_cache_identity(c).h3_text_visual_max_pixels:
        cmd += ["--h3_text_visual_max_pixels", str(pixels)]
    if tokens := _h3_cache_identity(c).h3_text_visual_max_tokens:
        cmd += ["--h3_text_visual_max_tokens", str(tokens)]
    if t.h3_nan_guard is False:
        cmd.append("--no_h3_nan_guard")
    cmd += extra_args
    return cmd


def _build_h3_full_finetune_cmd(config: ProjectConfig) -> list[str]:
    from musubi_tuner.gui_dashboard.h3_fft_advanced import parse_h3_fft_advanced

    from ..command_builder import _find_script, export_h3_training_dataset_toml

    t = config.h3_full_finetune
    c = config.caching
    advanced_tokens, advanced = parse_h3_fft_advanced(t.h3_advanced_options)

    def export_path(preferred: str, external: str, alternate: str) -> Path:
        root = Path(config.project_dir)
        target = root / preferred
        if external.strip():
            protected = Path(external)
            if not protected.is_absolute():
                protected = root / protected
            if target.resolve() == protected.resolve():
                return root / alternate
        return target

    cmd = _accelerate_launch_prefix("bf16", "")
    cmd += [_find_script("minimax_h3_train.py"), "--dit", t.h3_model, "--sdpa", "--full_bf16"]
    if t.dataset_config.strip():
        dataset_config = t.dataset_config
    else:
        training_path = export_path(
            "h3_training_dataset_config.toml", t.validation_dataset_config, "h3_fft_training_dataset_config.toml"
        )
        dataset_config = str(export_h3_training_dataset_toml(config, output_path=training_path))
    cmd += ["--dataset_config", dataset_config]
    cmd += [
        "--learning_rate",
        str(t.learning_rate),
        "--optimizer_type",
        "Adafactor",
        "--lr_scheduler",
        t.lr_scheduler,
        "--lr_warmup_steps",
        str(t.lr_warmup_steps),
        "--max_train_steps",
        str(t.max_train_steps),
        "--gradient_accumulation_steps",
        str(t.gradient_accumulation_steps),
        "--max_grad_norm",
        "0",
        "--h3_loss_balance",
        t.h3_loss_balance,
        "--h3_training_mode",
        t.h3_training_mode,
        "--output_name",
        t.output_name,
    ]
    if t.h3_timestep_sampling is not None:
        cmd += ["--timestep_sampling", t.h3_timestep_sampling]
    if t.optimizer_args.strip():
        cmd += ["--optimizer_args", *_split_cli_args(t.optimizer_args)]
    if t.output_dir:
        cmd += ["--output_dir", t.output_dir]
    if t.h3_one_frame:
        cmd.append("--one_frame")
    for field in (
        "adafactor_triton",
        "h3_apollo_mini",
        "block_swap_trainable_ring",
        "h3_split_trainable_ring",
        "h3_defer_ring_writeback",
        "h3_multi_timestep_per_clip",
        "h3_pack_clips",
        "h3_block_stationary_batch",
        "h3_immiscible",
        "skip_final_save",
        "save_state",
    ):
        if getattr(t, field):
            cmd.append(f"--{field}")
    if not t.mem_eff_save:
        cmd.append("--no_mem_eff_save")
    if "h3_text_visual_max_pixels" not in advanced and (pixels := _h3_cache_identity(c).h3_text_visual_max_pixels):
        cmd += ["--h3_text_visual_max_pixels", str(pixels)]
    if "h3_text_visual_max_tokens" not in advanced and (tokens := _h3_cache_identity(c).h3_text_visual_max_tokens):
        cmd += ["--h3_text_visual_max_tokens", str(tokens)]
    for name in (
        "h3_sequential_draws",
        "h3_pack_tokens",
        "h3_attention_kernel",
        "h3_linear_cache_dtype",
        "h3_linear_cache_blocks",
        "h3_linear_cache_mode",
        "h3_linear_cache_max_ram_gib",
        "h3_freeze_blocks",
    ):
        value = getattr(t, name)
        if value != type(t).model_fields[name].default:
            cmd += [f"--{name}", str(value)]
    if t.h3_bf16_tma_dw:
        cmd.append("--h3_bf16_tma_dw")
    # nargs="+": repeating the option would discard all but the last regex.
    if patterns := t.freeze_patterns():
        cmd += ["--h3_freeze_params", *patterns]
    if t.h3_attention_mxfp8 != "off":
        cmd += ["--h3_attention_mxfp8", t.h3_attention_mxfp8]
    if t.h3_quartet2_ffn:
        cmd += ["--h3_quartet2_ffn", "--h3_quartet2_backward", t.h3_quartet2_backward]
        if t.h3_quartet2_attention:
            cmd.append("--h3_quartet2_attention")
        if t.h3_quartet2_mxfp8_tail:
            cmd += ["--h3_quartet2_mxfp8_tail", str(t.h3_quartet2_mxfp8_tail)]
        if t.h3_quartet2_bf16_tail:
            cmd += ["--h3_quartet2_bf16_tail", str(t.h3_quartet2_bf16_tail)]
    if t.h3_checkpoint_keep != "none":
        cmd += ["--h3_checkpoint_keep", t.h3_checkpoint_keep]
    if t.blocks_to_swap:
        cmd += ["--blocks_to_swap", str(t.blocks_to_swap), "--block_swap_ring_size", str(t.block_swap_ring_size)]
    if t.use_pinned_memory_for_block_swap:
        cmd.append("--use_pinned_memory_for_block_swap")
    if t.block_swap_pin_pool_blocks != 1:
        cmd += ["--block_swap_pin_pool_blocks", str(t.block_swap_pin_pool_blocks)]
    if t.h3_short_batch_swap:
        cmd += ["--h3_short_batch_swap", str(t.h3_short_batch_swap), str(t.h3_short_batch_max_latent_frames)]
    for flag, value, default in (
        ("--reference_image_short_edge", c.h3_reference_image_short_edge, 2048),
        ("--reference_image_size_mode", c.h3_reference_image_size_mode, "short_edge"),
        ("--reference_image_max_pixels", c.h3_reference_image_max_pixels, 0),
        ("--reference_video_short_edge", c.h3_reference_video_short_edge, 768),
        ("--reference_video_max_pixels", c.h3_reference_video_max_pixels, 768 * 1344),
        ("--reference_video_fps", c.h3_reference_video_fps, 0.0),
    ):
        if value != default:
            cmd += [flag, str(value)]
    if t.save_every_n_steps is not None:
        cmd += ["--save_every_n_steps", str(t.save_every_n_steps)]
    if t.resume.strip():
        cmd += ["--resume", t.resume]
    elif t.autoresume:
        cmd.append("--autoresume")
    if t.resume_from_huggingface:
        cmd.append("--resume_from_huggingface")
    _append_sample_worker(cmd, t)
    if t.sample_prompts.strip():
        cmd += [
            "--sample_prompts",
            t.sample_prompts,
            "--text_encoder",
            c.h3_text_encoder,
        ]
        if c.h3_video_vae:
            cmd += ["--vae", c.h3_video_vae]
        if c.h3_audio_vae:
            cmd += ["--audio_vae", c.h3_audio_vae]
        if c.h3_tokenizer.strip():
            cmd += ["--tokenizer", c.h3_tokenizer]
        if c.h3_text_encoder_quantization != "none":
            cmd += ["--text_encoder_quantization", c.h3_text_encoder_quantization]
        if c.h3_text_encoder_blocks_to_stream:
            cmd += ["--h3_text_encoder_blocks_to_stream", str(c.h3_text_encoder_blocks_to_stream)]
        if c.h3_nvfp4_scaled_mm:
            cmd.append("--h3_nvfp4_scaled_mm")
    if t.sample_every_n_steps is not None:
        cmd += ["--sample_every_n_steps", str(t.sample_every_n_steps)]
    validation_config = t.validation_dataset_config if t.validation_dataset_config.strip() else ""
    if not validation_config and (t.validate_at_start or t.validate_every_n_steps) and config.dataset.validation_datasets:
        validation_path = export_path(
            "h3_validation_dataset_config.toml", t.dataset_config, "h3_fft_validation_dataset_config.toml"
        )
        validation_config = str(export_h3_validation_dataset_toml(config, output_path=validation_path))
    if validation_config:
        cmd += ["--validation_dataset_config", validation_config]
    if t.validate_at_start:
        cmd.append("--validate_at_start")
    if t.validate_every_n_steps is not None:
        cmd += ["--validate_every_n_steps", str(t.validate_every_n_steps)]
    cmd += advanced_tokens
    return cmd


def _set_cli_value(cmd: list[str], flag: str, value: str) -> None:
    if flag in cmd:
        index = cmd.index(flag)
        cmd[index + 1] = value
    else:
        cmd += [flag, value]


def _build_h3_slider_training_cmd(config: ProjectConfig, slider_toml: Path, *, prepare_files: bool = True) -> list[str]:
    """Adapt the established H3 training command to the opt-in slider driver."""
    from ..command_builder import _find_script

    c = config.caching
    s = config.slider
    cmd = _build_h3_training_cmd(config, prepare_files=prepare_files, method="slider")
    script_index = next(
        index
        for index, value in enumerate(cmd)
        if Path(value).name in {"minimax_h3_train_network.py", "minimax_h3_train_learned_context.py"}
    )
    cmd[script_index] = _find_script("minimax_h3_train_slider.py")
    cmd += ["--slider_config", str(slider_toml)]
    _set_cli_value(cmd, "--max_train_steps", str(s.max_train_steps))
    _set_cli_value(cmd, "--output_name", s.output_name or "h3_slider")

    if s.mode == "text":
        if "--text_encoder" not in cmd:
            cmd += ["--text_encoder", c.h3_text_encoder]
            if c.h3_tokenizer.strip():
                cmd += ["--tokenizer", c.h3_tokenizer]
            if c.h3_text_encoder_quantization != "none":
                cmd += ["--text_encoder_quantization", c.h3_text_encoder_quantization]
            if c.h3_text_encoder_blocks_to_stream:
                cmd += ["--h3_text_encoder_blocks_to_stream", str(c.h3_text_encoder_blocks_to_stream)]
            if c.h3_nvfp4_scaled_mm:
                cmd.append("--h3_nvfp4_scaled_mm")
    return cmd
