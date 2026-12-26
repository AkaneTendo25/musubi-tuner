from __future__ import annotations

import sys

from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.gui_dashboard.toml_export import _write_slider_toml, build_slider_toml_path, export_dataset_toml
from musubi_tuner.model_defaults import DEFAULT_LTX2_CHECKPOINT_NAME

from .common import (
    _accelerate_launch_prefix,
    _append_h2d_block_swap_args,
    _append_key_value_args,
    _append_optional,
    _append_resume_args,
    _compile_dynamic_value,
    _default_model_dir,
    _effective_cache_preview_input,
    _effective_cache_preview_output,
    _effective_caching_sample_prompts,
    _effective_gemma_root,
    _effective_gemma_safetensors,
    _effective_ltx2_checkpoint,
    _effective_output_dir,
    _effective_training_network_module,
    _effective_training_sample_prompts,
    _split_cli_args,
    _training_network_args_parts,
    _write_remote_stage_orchestrator_config,
)
from .h3 import (
    _build_h3_cache_latents_cmd,
    _build_h3_cache_text_cmd,
    _build_h3_inference_cmd,
    _build_h3_slider_training_cmd,
    _h3_generated_input_path,
    _h3_training_input_sources,
)


def build_cache_latents_cmd(config: ProjectConfig) -> list[str]:
    """Build CLI args for ltx2_cache_latents.py."""
    from ..command_builder import _find_script

    if config.caching.model_type == "minimax_h3":
        return _build_h3_cache_latents_cmd(config)
    toml_path = export_dataset_toml(config)
    c = config.caching
    t = config.training
    ltx2_checkpoint = _effective_ltx2_checkpoint(config, c.ltx2_checkpoint)
    sample_prompts = _effective_caching_sample_prompts(config)

    cmd = [
        sys.executable,
        "-u",
        _find_script("ltx2_cache_latents.py"),
        "--dataset_config",
        str(toml_path),
        "--ltx2_checkpoint",
        ltx2_checkpoint,
        "--ltx2_mode",
        c.ltx2_mode,
    ]

    if c.vae_dtype:
        cmd += ["--vae_dtype", c.vae_dtype]
    if c.device:
        cmd += ["--device", c.device]
    if c.skip_existing:
        cmd.append("--skip_existing")
    if getattr(c, "faster_check", False):
        cmd.append("--faster_check")
    if c.atomic_cache_writes:
        cmd.append("--atomic_cache_writes")
    if c.keep_cache:
        cmd.append("--keep_cache")
    if c.num_workers is not None:
        cmd += ["--num_workers", str(c.num_workers)]
    if getattr(c, "cache_distributed", False):
        cmd.append("--cache_distributed")
    if c.cpu_staged_checkpoint_loading:
        cmd.append("--cpu_staged_checkpoint_loading")
    if getattr(c, "video_decode_backend", None):
        cmd += ["--video_decode_backend", c.video_decode_backend]
    if getattr(c, "video_decode_device", None):
        cmd += ["--video_decode_device", c.video_decode_device]
    if c.vae_chunk_size is not None:
        cmd += ["--vae_chunk_size", str(c.vae_chunk_size)]
    if c.vae_spatial_tile_size is not None:
        cmd += ["--vae_spatial_tile_size", str(c.vae_spatial_tile_size)]
    if c.vae_spatial_tile_overlap is not None:
        cmd += ["--vae_spatial_tile_overlap", str(c.vae_spatial_tile_overlap)]
    if c.vae_temporal_tile_size is not None:
        cmd += ["--vae_temporal_tile_size", str(c.vae_temporal_tile_size)]
    if c.vae_temporal_tile_overlap is not None:
        cmd += ["--vae_temporal_tile_overlap", str(c.vae_temporal_tile_overlap)]

    # Reference (V2V)
    if c.reference_frames != 1:
        cmd += ["--reference_frames", str(c.reference_frames)]
    if c.reference_downscale != 1:
        cmd += ["--reference_downscale", str(c.reference_downscale)]
    if getattr(c, "reference_temporal_scale", 1) != 1:
        cmd += ["--reference_temporal_scale", str(c.reference_temporal_scale)]

    # Audio source options
    if c.ltx2_mode in ("av", "audio"):
        cmd += ["--ltx2_audio_source", c.ltx2_audio_source]
        if c.ltx2_audio_source == "audio_files" and c.ltx2_audio_dir:
            cmd += ["--ltx2_audio_dir", c.ltx2_audio_dir]
            if c.ltx2_audio_ext:
                cmd += ["--ltx2_audio_ext", c.ltx2_audio_ext]
        if c.ltx2_audio_dtype:
            cmd += ["--ltx2_audio_dtype", c.ltx2_audio_dtype]
        if c.audio_video_latent_channels is not None:
            cmd += ["--audio_video_latent_channels", str(c.audio_video_latent_channels)]
        if c.audio_video_latent_dtype:
            cmd += ["--audio_video_latent_dtype", c.audio_video_latent_dtype]
        if c.audio_only_target_resolution is not None:
            cmd += ["--audio_only_target_resolution", str(c.audio_only_target_resolution)]
        if c.audio_only_target_fps is not None:
            cmd += ["--audio_only_target_fps", str(c.audio_only_target_fps)]
        if c.audio_only_sequence_resolution != 64:
            cmd += ["--audio_only_sequence_resolution", str(c.audio_only_sequence_resolution)]

    # I2V latent precaching
    if c.precache_sample_latents and sample_prompts:
        cmd.append("--precache_sample_latents")
        cmd += ["--sample_prompts", sample_prompts]
        cmd += ["--ltx_version", t.ltx_version]
        cmd += ["--sample_sampling_preset", t.sample_sampling_preset]
        _append_optional(cmd, "--height", t.height)
        _append_optional(cmd, "--width", t.width)
        _append_optional(cmd, "--sample_num_frames", t.sample_num_frames)
        if c.sample_latents_cache:
            cmd += ["--sample_latents_cache", c.sample_latents_cache]

    if c.save_dataset_manifest:
        cmd += ["--save_dataset_manifest", c.save_dataset_manifest]
    if getattr(c, "preserve_audio_timing", False):
        cmd.append("--preserve_audio_timing")

    cmd += _split_cli_args(c.cache_latents_extra_args)
    return cmd


def build_cache_text_cmd(config: ProjectConfig) -> list[str]:
    """Build CLI args for ltx2_cache_text_encoder_outputs.py."""
    from ..command_builder import _find_script

    if config.caching.model_type == "minimax_h3":
        return _build_h3_cache_text_cmd(config)
    toml_path = export_dataset_toml(config)
    c = config.caching
    t = config.training
    ltx2_checkpoint = _effective_ltx2_checkpoint(config, c.ltx2_checkpoint)
    gemma_safetensors = _effective_gemma_safetensors(config, c.gemma_safetensors, c.gemma_root)
    gemma_root = _effective_gemma_root(config, c.gemma_root, gemma_safetensors)
    sample_prompts = _effective_caching_sample_prompts(config)

    cmd = [
        sys.executable,
        "-u",
        _find_script("ltx2_cache_text_encoder_outputs.py"),
        "--dataset_config",
        str(toml_path),
        "--ltx2_checkpoint",
        ltx2_checkpoint,
        "--ltx2_mode",
        c.ltx2_mode,
    ]

    if gemma_root:
        cmd += ["--gemma_root", gemma_root]
    if gemma_safetensors:
        cmd += ["--gemma_safetensors", gemma_safetensors]
    if c.ltx2_text_encoder_checkpoint:
        cmd += ["--ltx2_text_encoder_checkpoint", c.ltx2_text_encoder_checkpoint]
    if c.mixed_precision != "no":
        cmd += ["--mixed_precision", c.mixed_precision]
    if c.skip_existing:
        cmd.append("--skip_existing")
    if getattr(c, "faster_check", False):
        cmd.append("--faster_check")
    if c.atomic_cache_writes:
        cmd.append("--atomic_cache_writes")
    if c.keep_cache:
        cmd.append("--keep_cache")
    if c.num_workers is not None:
        cmd += ["--num_workers", str(c.num_workers)]
    if getattr(c, "cache_distributed", False):
        cmd.append("--cache_distributed")
    if c.cpu_staged_checkpoint_loading:
        cmd.append("--cpu_staged_checkpoint_loading")
    if c.gemma_load_in_8bit:
        cmd.append("--gemma_load_in_8bit")
    if c.gemma_load_in_4bit:
        cmd.append("--gemma_load_in_4bit")
        cmd += ["--gemma_bnb_4bit_quant_type", c.gemma_bnb_4bit_quant_type]
    if c.gemma_bnb_4bit_disable_double_quant:
        cmd.append("--gemma_bnb_4bit_disable_double_quant")
    if c.gemma_bnb_4bit_compute_dtype != "auto":
        cmd += ["--gemma_bnb_4bit_compute_dtype", c.gemma_bnb_4bit_compute_dtype]
    if c.gemma_fp8_weight_offload:
        cmd.append("--gemma_fp8_weight_offload")
    else:
        cmd.append("--no-gemma_fp8_weight_offload")

    # Precaching
    if c.precache_sample_prompts and sample_prompts:
        cmd.append("--precache_sample_prompts")
        cmd += ["--sample_prompts", sample_prompts]
        cmd += ["--ltx_version", t.ltx_version]
        cmd += ["--sample_sampling_preset", t.sample_sampling_preset]
        if t.sample_use_default_negative_prompt is True:
            cmd.append("--sample_use_default_negative_prompt")
        elif t.sample_use_default_negative_prompt is False:
            cmd.append("--no-sample_use_default_negative_prompt")
        _append_optional(cmd, "--guidance_scale", t.guidance_scale)
        _append_optional(cmd, "--video_cfg_scale", t.video_cfg_scale)
        _append_optional(cmd, "--audio_cfg_scale", t.audio_cfg_scale)
        if c.sample_prompts_cache:
            cmd += ["--sample_prompts_cache", c.sample_prompts_cache]
    if c.precache_preservation_prompts:
        cmd.append("--precache_preservation_prompts")
        if c.preservation_prompts_cache:
            cmd += ["--preservation_prompts_cache", c.preservation_prompts_cache]
        if c.blank_preservation:
            cmd.append("--blank_preservation")
        if c.dop:
            cmd.append("--dop")
            if c.dop_class_prompt:
                cmd += ["--dop_class_prompt", c.dop_class_prompt]
            dop_cache_args: list[str] = []
            _append_key_value_args(dop_cache_args, c.dop_args)
            if c.dop_mode != "fixed":
                dop_cache_args.append(f"mode={c.dop_mode}")
            if c.dop_trigger:
                dop_cache_args.append(f"trigger={c.dop_trigger}")
            if c.dop_replacements:
                dop_cache_args.append(f"replace={c.dop_replacements}")
            if c.dop_prompt_bank:
                dop_cache_args.append(f"bank={c.dop_prompt_bank}")
            if dop_cache_args:
                cmd += ["--dop_args"] + dop_cache_args

    if c.cache_before_connector:
        cmd.append("--cache_before_connector")

    cmd += _split_cli_args(c.cache_text_extra_args)
    return cmd


def build_cache_preview_cmd(config: ProjectConfig) -> list[str]:
    """Build CLI args for ltx2_cache_preview.py."""
    from ..command_builder import _find_script

    c = config.caching
    cmd = [
        sys.executable,
        "-u",
        _find_script("ltx2_cache_preview.py"),
        "--input",
        _effective_cache_preview_input(config),
        "--output",
        _effective_cache_preview_output(config),
        "--fps",
        str(c.cache_preview_fps),
    ]

    if c.cache_preview_decode:
        cmd += ["--checkpoint", _effective_ltx2_checkpoint(config, c.ltx2_checkpoint)]
        if c.cache_preview_device:
            cmd += ["--device", c.cache_preview_device]
        if c.cache_preview_dtype:
            cmd += ["--dtype", c.cache_preview_dtype]
    else:
        cmd.append("--no_decode")

    if c.cache_preview_stats:
        cmd.append("--stats")
    if c.cache_preview_fail_on_error:
        cmd.append("--fail_on_error")
    if c.cache_preview_check_source:
        cmd.append("--check_source")
    if c.cache_preview_require_companions.strip():
        cmd += ["--require_companions", c.cache_preview_require_companions.strip()]
    cmd += ["--av_duration_tolerance", str(c.cache_preview_av_duration_tolerance)]
    if c.cache_preview_limit is not None:
        cmd += ["--limit", str(c.cache_preview_limit)]
    return cmd


def build_inference_cmd(config: ProjectConfig) -> list[str]:
    """Build CLI args for ltx2_generate_video.py."""
    from ..command_builder import _find_script

    if config.inference.model_type == "minimax_h3":
        return _build_h3_inference_cmd(config)
    s = config.inference
    gemma_safetensors = _effective_gemma_safetensors(config, s.gemma_safetensors, s.gemma_root)
    gemma_root = _effective_gemma_root(config, s.gemma_root, gemma_safetensors)

    cmd = [
        sys.executable,
        "-u",
        _find_script("ltx2_generate_video.py"),
        "--ltx2_checkpoint",
        s.ltx2_checkpoint,
        "--ltx2_mode",
        s.ltx2_mode,
    ]

    if s.vae:
        cmd += ["--vae", s.vae]
    if s.vae_dtype:
        cmd += ["--vae_dtype", s.vae_dtype]
    if s.device:
        cmd += ["--device", s.device]
    if gemma_root:
        cmd += ["--gemma_root", gemma_root]
    if gemma_safetensors:
        cmd += ["--gemma_safetensors", gemma_safetensors]

    # LoRA
    if s.lora_weight:
        cmd += ["--lora_weight"] + _split_cli_args(s.lora_weight)
        multiplier = s.lora_multiplier
        if isinstance(multiplier, list):
            multiplier = multiplier[0] if multiplier else 1.0
        cmd += ["--lora_multiplier", str(multiplier)]
    if s.include_patterns:
        cmd += ["--include_patterns"] + _split_cli_args(s.include_patterns)
    if s.exclude_patterns:
        cmd += ["--exclude_patterns"] + _split_cli_args(s.exclude_patterns)

    # Prompt
    if s.prompt:
        cmd += ["--prompt", s.prompt]
    if s.negative_prompt:
        cmd += ["--negative_prompt", s.negative_prompt]
    if s.from_file:
        cmd += ["--from_file", s.from_file]

    # Sampling params
    cmd += ["--sampling_preset", s.sampling_preset]
    if s.sample_sigma_schedule != "auto":
        cmd += ["--sample_sigma_schedule", s.sample_sigma_schedule]
    if s.sample_sampler != "auto":
        cmd += ["--sample_sampler", s.sample_sampler]
    if s.use_default_negative_prompt is True:
        cmd.append("--use_default_negative_prompt")
    elif s.use_default_negative_prompt is False:
        cmd.append("--no-use_default_negative_prompt")
    _append_optional(cmd, "--height", s.height)
    _append_optional(cmd, "--width", s.width)
    _append_optional(cmd, "--frame_count", s.frame_count)
    _append_optional(cmd, "--frame_rate", s.frame_rate)
    _append_optional(cmd, "--sample_steps", s.sample_steps)
    _append_optional(cmd, "--guidance_scale", s.guidance_scale)
    if s.cfg_scale is not None:
        cmd += ["--cfg_scale", str(s.cfg_scale)]
    cmd += ["--discrete_flow_shift", str(s.discrete_flow_shift)]
    if s.seed is not None:
        cmd += ["--seed", str(s.seed)]
    _append_optional(cmd, "--video_cfg_scale", s.video_cfg_scale)
    _append_optional(cmd, "--audio_cfg_scale", s.audio_cfg_scale)
    _append_optional(cmd, "--video_modality_scale", s.video_modality_scale)
    _append_optional(cmd, "--audio_modality_scale", s.audio_modality_scale)
    _append_optional(cmd, "--video_rescale_scale", s.video_rescale_scale)
    _append_optional(cmd, "--audio_rescale_scale", s.audio_rescale_scale)
    if s.stg_scale is not None:
        cmd += ["--stg_scale", str(s.stg_scale)]
    if s.stg_blocks:
        cmd += ["--stg_blocks"] + _split_cli_args(s.stg_blocks)
    if s.stg_mode:
        cmd += ["--stg_mode", s.stg_mode]
    if s.rescale_scale is not None:
        cmd += ["--rescale_scale", str(s.rescale_scale)]
    if s.av_bimodal_cfg is True:
        cmd.append("--av_bimodal_cfg")
    elif s.av_bimodal_cfg is False:
        cmd.append("--no-av_bimodal_cfg")
    _append_optional(cmd, "--av_bimodal_scale", s.av_bimodal_scale)

    # Precision
    if s.mixed_precision != "no":
        cmd += ["--mixed_precision", s.mixed_precision]
    cmd += ["--attn_mode", s.attn_mode]
    if s.flash_attn:
        cmd.append("--flash_attn")
    if s.flash3:
        cmd.append("--flash3")
    if getattr(s, "cudnn_attn", False):
        cmd.append("--cudnn_attn")
    if s.sdpa:
        cmd.append("--sdpa")
    if s.xformers:
        cmd.append("--xformers")
    if s.fp8_base:
        cmd.append("--fp8_base")
    if s.fp8_scaled:
        cmd.append("--fp8_scaled")
    if getattr(s, "fp8_keep_blocks", ""):
        cmd += ["--fp8_keep_blocks", s.fp8_keep_blocks]
    if s.fp8_w8a8:
        cmd.append("--fp8_w8a8")
    if s.w8a8_mode != "int8":
        cmd += ["--w8a8_mode", s.w8a8_mode]
    if s.fp8_w8a8 and s.w8a8_mode == "int8" and getattr(s, "w8a8_backend", None):
        cmd += ["--w8a8_backend", s.w8a8_backend]
    if s.fp8_upcast:
        cmd.append("--fp8_upcast")
    if s.fp8_upcast_stochastic:
        cmd.append("--fp8_upcast_stochastic")
    if s.fp8_upcast_seed != 0:
        cmd += ["--fp8_upcast_seed", str(s.fp8_upcast_seed)]
    if s.nf4_base:
        cmd.append("--nf4_base")
    if s.nf4_block_size != 64:
        cmd += ["--nf4_block_size", str(s.nf4_block_size)]
    if s.loftq_init:
        cmd.append("--loftq_init")
    if s.loftq_iters != 2:
        cmd += ["--loftq_iters", str(s.loftq_iters)]
    if s.awq_calibration:
        cmd.append("--awq_calibration")
    if s.awq_alpha != 0.25:
        cmd += ["--awq_alpha", str(s.awq_alpha)]
    if s.awq_num_batches != 8:
        cmd += ["--awq_num_batches", str(s.awq_num_batches)]
    if s.network_dim:
        cmd += ["--network_dim", str(s.network_dim)]
    if s.split_attn_target:
        cmd += ["--split_attn_target"] + _split_cli_args(s.split_attn_target)
    if s.split_attn_mode:
        cmd += ["--split_attn_mode", s.split_attn_mode]
    if s.split_attn_chunk_size:
        cmd += ["--split_attn_chunk_size", str(s.split_attn_chunk_size)]
    if s.ffn_chunk_target:
        cmd += ["--ffn_chunk_target"] + _split_cli_args(s.ffn_chunk_target)
    if s.ffn_chunk_size:
        cmd += ["--ffn_chunk_size", str(s.ffn_chunk_size)]

    # Gemma quantization
    if s.gemma_load_in_8bit:
        cmd.append("--gemma_load_in_8bit")
    if s.gemma_load_in_4bit:
        cmd.append("--gemma_load_in_4bit")
        if s.gemma_bnb_4bit_quant_type != "nf4":
            cmd += ["--gemma_bnb_4bit_quant_type", s.gemma_bnb_4bit_quant_type]
    if s.gemma_bnb_4bit_disable_double_quant:
        cmd.append("--gemma_bnb_4bit_disable_double_quant")
    if s.gemma_fp8_weight_offload:
        cmd.append("--gemma_fp8_weight_offload")
    else:
        cmd.append("--no-gemma_fp8_weight_offload")

    # Memory
    if s.offloading:
        cmd.append("--sample_with_offloading")
    if s.blocks_to_swap is not None:
        cmd += ["--blocks_to_swap", str(s.blocks_to_swap)]
    if s.use_pinned_memory_for_block_swap:
        cmd.append("--use_pinned_memory_for_block_swap")

    # Conditioning
    if not s.sample_i2v_token_timestep_mask:
        cmd.append("--no-sample_i2v_token_timestep_mask")
    if s.reference_downscale != 1:
        cmd += ["--reference_downscale", str(s.reference_downscale)]
    if getattr(s, "reference_temporal_scale", 1) != 1:
        cmd += ["--reference_temporal_scale", str(s.reference_temporal_scale)]
    if s.reference_frames != 1:
        cmd += ["--reference_frames", str(s.reference_frames)]
    if s.sample_include_reference:
        cmd.append("--sample_include_reference")
    if s.reference_image:
        cmd += ["--reference_image", s.reference_image]
    if s.reference_video:
        cmd += ["--reference_video", s.reference_video]
    if getattr(s, "reference_audio", ""):
        cmd += ["--reference_audio", s.reference_audio]
    if getattr(s, "ic_lora_strategy", "auto") not in ("", "auto"):
        cmd += ["--ic_lora_strategy", s.ic_lora_strategy]
    if getattr(s, "av_cross_attention_mode", "both") not in ("", "both"):
        cmd += ["--av_cross_attention_mode", s.av_cross_attention_mode]
    if getattr(s, "inpaint_mask", ""):
        cmd += ["--inpaint_mask", s.inpaint_mask]
    if getattr(s, "inpaint_source", ""):
        cmd += ["--inpaint_source", s.inpaint_source]
    if getattr(s, "inpaint_invert", None) is True:
        cmd.append("--inpaint_invert")
    elif getattr(s, "inpaint_invert", None) is False:
        cmd.append("--no-inpaint_invert")
    if getattr(s, "inpaint_threshold", None) is not None:
        cmd += ["--inpaint_threshold", str(s.inpaint_threshold)]
    if getattr(s, "extend_prefix", ""):
        cmd += ["--extend_prefix", s.extend_prefix]
    if getattr(s, "extend_prefix_frames", None) is not None:
        cmd += ["--extend_prefix_frames", str(s.extend_prefix_frames)]
    if getattr(s, "outpaint_region", ""):
        cmd += ["--outpaint_region", s.outpaint_region]
    if getattr(s, "outpaint_source", ""):
        cmd += ["--outpaint_source", s.outpaint_source]
    if getattr(s, "drive_video", ""):
        cmd += ["--drive_video", s.drive_video]
    if getattr(s, "drive_audio", ""):
        cmd += ["--drive_audio", s.drive_audio]
    if getattr(s, "audio_prefix", ""):
        cmd += ["--audio_prefix", s.audio_prefix]
    if getattr(s, "audio_prefix_seconds", None) is not None:
        cmd += ["--audio_prefix_seconds", str(s.audio_prefix_seconds)]
    if getattr(s, "audio_inpaint_audio", ""):
        cmd += ["--audio_inpaint_audio", s.audio_inpaint_audio]
    if getattr(s, "audio_inpaint_interval", ""):
        cmd += ["--audio_inpaint_interval", s.audio_inpaint_interval]

    # Audio / decode
    if s.sample_disable_audio:
        cmd.append("--sample_disable_audio")
    if s.sample_audio_only:
        cmd.append("--sample_audio_only")
    if s.sample_merge_audio:
        cmd.append("--sample_merge_audio")
    if not s.sample_audio_subprocess:
        cmd.append("--no-sample_audio_subprocess")
    if s.sample_two_stage:
        cmd.append("--sample_two_stage")
        if s.spatial_upsampler_path:
            cmd += ["--spatial_upsampler_path", s.spatial_upsampler_path]
        if getattr(s, "temporal_upsampler_path", ""):
            cmd += ["--temporal_upsampler_path", s.temporal_upsampler_path]
        if s.distilled_lora_path:
            cmd += ["--distilled_lora_path", s.distilled_lora_path]
        if s.sample_stage2_steps != 3:
            cmd += ["--sample_stage2_steps", str(s.sample_stage2_steps)]
        if s.sample_stage1_distilled_lora_multiplier is not None:
            cmd += [
                "--sample_stage1_distilled_lora_multiplier",
                str(s.sample_stage1_distilled_lora_multiplier),
            ]
        if s.sample_stage2_distilled_lora_multiplier is not None:
            cmd += [
                "--sample_stage2_distilled_lora_multiplier",
                str(s.sample_stage2_distilled_lora_multiplier),
            ]
    if s.sample_tiled_vae:
        cmd.append("--sample_tiled_vae")
    if s.sample_vae_tile_size != 512:
        cmd += ["--sample_vae_tile_size", str(s.sample_vae_tile_size)]
    if s.sample_vae_tile_overlap != 64:
        cmd += ["--sample_vae_tile_overlap", str(s.sample_vae_tile_overlap)]
    if s.sample_vae_temporal_tile_size != 0:
        cmd += ["--sample_vae_temporal_tile_size", str(s.sample_vae_temporal_tile_size)]
    if s.sample_vae_temporal_tile_overlap != 8:
        cmd += ["--sample_vae_temporal_tile_overlap", str(s.sample_vae_temporal_tile_overlap)]
    if s.sample_disable_flash_attn:
        cmd.append("--sample_disable_flash_attn")

    # Precached inputs
    if s.use_precached_sample_prompts:
        cmd.append("--use_precached_sample_prompts")
    if s.sample_prompts_cache:
        cmd += ["--sample_prompts_cache", s.sample_prompts_cache]
    if s.use_precached_sample_latents:
        cmd.append("--use_precached_sample_latents")
    if s.sample_latents_cache:
        cmd += ["--sample_latents_cache", s.sample_latents_cache]

    # Output
    if s.output_dir:
        cmd += ["--output_dir", s.output_dir]
    if s.output_name:
        cmd += ["--output_name", s.output_name]

    cmd += _split_cli_args(s.extra_args)
    return cmd


def _remote_stage_server_arglist(config: ProjectConfig) -> list[str]:
    r = config.remote_stage_server
    ltx2_checkpoint = (
        r.ltx2_checkpoint or config.default_ltx2_checkpoint or str(_default_model_dir(config) / DEFAULT_LTX2_CHECKPOINT_NAME)
    )

    cmd: list[str] = [
        "--ltx2_checkpoint",
        ltx2_checkpoint,
        "--bind",
        r.bind,
        "--port",
        str(r.port),
        "--device",
        r.device,
        "--dtype",
        r.dtype,
        "--split",
        str(r.split),
    ]

    if r.end != -1:
        cmd += ["--end", str(r.end)]
    if r.load_device:
        cmd += ["--load_device", r.load_device]
    if r.trainable:
        cmd.append("--trainable")
        if r.trainable_scope != "auto":
            cmd += ["--trainable_scope", r.trainable_scope]
        if r.learning_rate is not None:
            cmd += ["--learning_rate", str(r.learning_rate)]
        if r.weight_decay != 0.01:
            cmd += ["--weight_decay", str(r.weight_decay)]
        if r.max_grad_norm != 0.0:
            cmd += ["--max_grad_norm", str(r.max_grad_norm)]
    if r.prune_non_stage_blocks:
        cmd.append("--prune_non_stage_blocks")
    if r.stage_only_device_placement:
        cmd.append("--stage_only_device_placement")
    if r.full_model_device_placement:
        cmd.append("--full_model_device_placement")
    if r.block_only_load:
        cmd.append("--block_only_load")
    if r.network_module:
        cmd += ["--network_module", r.network_module]
    if r.network_dim is not None:
        cmd += ["--network_dim", str(r.network_dim)]
    if r.network_alpha is not None:
        cmd += ["--network_alpha", str(r.network_alpha)]
    if r.network_dropout is not None:
        cmd += ["--network_dropout", str(r.network_dropout)]
    if r.network_args:
        cmd += ["--network_args"] + _split_cli_args(r.network_args)
    if r.network_weights:
        cmd += ["--network_weights", r.network_weights]
    if r.network_lr is not None:
        cmd += ["--network_lr", str(r.network_lr)]
    if r.ltx2_mode:
        cmd += ["--ltx2_mode", r.ltx2_mode]
    if r.ltx2_audio_only_model:
        cmd.append("--ltx2_audio_only_model")
    if r.attn_mode:
        cmd += ["--attn_mode", r.attn_mode]
    if r.fp8_scaled:
        cmd.append("--fp8_scaled")
    if r.fp8_w8a8:
        cmd.append("--fp8_w8a8")
        if r.w8a8_mode != "int8":
            cmd += ["--w8a8_mode", r.w8a8_mode]
    if r.fp8_w8a8 and r.w8a8_mode == "int8" and getattr(r, "w8a8_backend", None):
        cmd += ["--w8a8_backend", r.w8a8_backend]
    if r.fp8_upcast:
        cmd.append("--fp8_upcast")
    if r.fp8_upcast_stochastic:
        cmd.append("--fp8_upcast_stochastic")
    if r.fp8_upcast_seed != 0:
        cmd += ["--fp8_upcast_seed", str(r.fp8_upcast_seed)]
    if r.fp8_keep_blocks:
        cmd += ["--fp8_keep_blocks", r.fp8_keep_blocks]
    if r.nf4_base:
        cmd.append("--nf4_base")
    if r.nf4_block_size != 32:
        cmd += ["--nf4_block_size", str(r.nf4_block_size)]
    if r.split_attn_target:
        cmd += ["--split_attn_target", r.split_attn_target]
    if r.split_attn_mode:
        cmd += ["--split_attn_mode", r.split_attn_mode]
    if r.split_attn_chunk_size:
        cmd += ["--split_attn_chunk_size", str(r.split_attn_chunk_size)]
    if r.ffn_chunk_target:
        cmd += ["--ffn_chunk_target", r.ffn_chunk_target]
    if r.ffn_chunk_size:
        cmd += ["--ffn_chunk_size", str(r.ffn_chunk_size)]
    if r.quantize_device:
        cmd += ["--quantize_device", r.quantize_device]
    if r.int8_block_size != 256:
        cmd += ["--int8_block_size", str(r.int8_block_size)]
    if r.log_level and r.log_level != "INFO":
        cmd += ["--log_level", r.log_level]

    cmd += _split_cli_args(r.extra_args)
    return cmd


def build_remote_stage_server_cmd(config: ProjectConfig) -> list[str]:
    """Build CLI args for ltx2_remote_stage_server.py."""
    from ..command_builder import _find_script

    return [
        sys.executable,
        "-u",
        _find_script("ltx2_remote_stage_server.py"),
        *_remote_stage_server_arglist(config),
    ]


def build_remote_stage_launcher_cmd(config: ProjectConfig) -> list[str]:
    """Build CLI args for ltx2_remote_stage_launcher.py."""
    from ..command_builder import _find_script

    launcher_config_path = _write_remote_stage_orchestrator_config(config)
    return [
        sys.executable,
        "-u",
        _find_script("ltx2_remote_stage_launcher.py"),
        "--project_config_json",
        str(launcher_config_path),
    ]


def build_slider_training_cmd(config: ProjectConfig) -> list[str]:
    """Build CLI args for slider LoRA training via accelerate launch.

    Shared settings (model, LoRA, optimizer, memory, output) are inherited
    from the training config.  Only slider-specific values (steps, output name,
    slider config, latent dims) come from ``config.slider``.
    """
    from ..command_builder import _find_script

    s = config.slider
    t = config.training
    if t.model_type == "minimax_h3":
        _, _, protected, _, source_error = _h3_training_input_sources(config, "slider")
        slider_toml = _h3_generated_input_path(config, "slider_config.toml", protected)
        if not source_error:
            slider_toml = _write_slider_toml(config, slider_toml)
        return _build_h3_slider_training_cmd(config, slider_toml, prepare_files=not bool(source_error))
    slider_toml = _write_slider_toml(config, build_slider_toml_path(config))
    ltx2_checkpoint = _effective_ltx2_checkpoint(config, t.ltx2_checkpoint)
    gemma_safetensors = _effective_gemma_safetensors(config, t.gemma_safetensors, t.gemma_root)
    gemma_root = _effective_gemma_root(config, t.gemma_root, gemma_safetensors)
    network_module = _effective_training_network_module(t)
    network_args_parts = _training_network_args_parts(t)

    cmd = _accelerate_launch_prefix(t.mixed_precision, s.accelerate_extra_args)
    cmd.append(_find_script("ltx2_train_slider.py"))

    # Slider config
    cmd += ["--slider_config", str(slider_toml)]

    # Model — from training config
    cmd += ["--ltx2_checkpoint", ltx2_checkpoint]
    if gemma_root:
        cmd += ["--gemma_root", gemma_root]
    if gemma_safetensors:
        cmd += ["--gemma_safetensors", gemma_safetensors]
    if t.ltx2_mode:
        cmd += ["--ltx2_mode", t.ltx2_mode]
    if t.ltx_version:
        cmd += ["--ltx_version", t.ltx_version]
    if t.vae_dtype:
        cmd += ["--vae_dtype", t.vae_dtype]
    if s.mode == "ic_reference":
        cmd += ["--lora_target_preset", "v2v"]
        cmd += ["--ic_lora_strategy", "v2v"]
    elif t.lora_target_preset:
        cmd += ["--lora_target_preset", t.lora_target_preset]
    if t.fp8_base:
        cmd.append("--fp8_base")
    if t.fp8_scaled:
        cmd.append("--fp8_scaled")
    if getattr(t, "fp8_keep_blocks", ""):
        cmd += ["--fp8_keep_blocks", t.fp8_keep_blocks]
    if t.flash_attn:
        cmd.append("--flash_attn")
    if t.flash3:
        cmd.append("--flash3")
    if getattr(t, "cudnn_attn", False):
        cmd.append("--cudnn_attn")
    if t.sdpa:
        cmd.append("--sdpa")
    if t.sage_attn:
        cmd.append("--sage_attn")
    if t.xformers:
        cmd.append("--xformers")
    if t.gemma_load_in_8bit:
        cmd.append("--gemma_load_in_8bit")
    if t.gemma_load_in_4bit:
        cmd.append("--gemma_load_in_4bit")
    if t.gemma_bnb_use_local_rank:
        cmd.append("--gemma_bnb_use_local_rank")
    if t.gemma_fp8_weight_offload:
        cmd.append("--gemma_fp8_weight_offload")
    else:
        cmd.append("--no-gemma_fp8_weight_offload")

    # Text mode latent dimensions — slider-specific
    if s.mode == "text":
        cmd += ["--latent_frames", str(s.latent_frames)]
        cmd += ["--latent_height", str(s.latent_height)]
        cmd += ["--latent_width", str(s.latent_width)]
    else:
        # First-frame conditioning probability — only meaningful for reference
        # (image/video pair) sliders, read by the reference training step.
        cmd += ["--ltx2_first_frame_conditioning_p", str(t.ltx2_first_frame_conditioning_p)]
    if s.guidance_strength != 1.0:
        cmd += ["--guidance_strength", str(s.guidance_strength)]
    if s.sample_slider_range != "-2,-1,0,1,2":
        cmd += ["--sample_slider_range", s.sample_slider_range]

    # LoRA — from training config
    cmd += ["--network_module", network_module]
    if t.network_dim is not None:
        cmd += ["--network_dim", str(t.network_dim)]
    if t.network_alpha != 1:
        cmd += ["--network_alpha", str(t.network_alpha)]
    if network_args_parts:
        cmd += ["--network_args"] + network_args_parts

    # Additional LoRA options inherited from the training config.
    if t.network_weights:
        cmd += ["--network_weights", t.network_weights]
    if t.network_dropout is not None:
        cmd += ["--network_dropout", str(t.network_dropout)]
    if t.scale_weight_norms is not None:
        cmd += ["--scale_weight_norms", str(t.scale_weight_norms)]

    # Optimizer — from training config
    cmd += ["--learning_rate", str(t.learning_rate)]
    if t.optimizer_type:
        cmd += ["--optimizer_type", t.optimizer_type]
    if t.optimizer_args:
        cmd += ["--optimizer_args"] + _split_cli_args(t.optimizer_args)
    cmd += ["--gradient_accumulation_steps", str(t.gradient_accumulation_steps)]
    cmd += ["--max_grad_norm", str(t.max_grad_norm)]

    # LR scheduler — from training config
    cmd += ["--lr_scheduler", t.lr_scheduler]
    cmd += ["--lr_warmup_steps", str(t.lr_warmup_steps)]
    if t.lr_decay_steps is not None:
        cmd += ["--lr_decay_steps", str(t.lr_decay_steps)]
    if t.lr_scheduler_num_cycles is not None:
        cmd += ["--lr_scheduler_num_cycles", str(t.lr_scheduler_num_cycles)]
    if t.lr_scheduler_power is not None:
        cmd += ["--lr_scheduler_power", str(t.lr_scheduler_power)]
    if t.lr_scheduler_min_lr_ratio is not None:
        cmd += ["--lr_scheduler_min_lr_ratio", str(t.lr_scheduler_min_lr_ratio)]
    if t.lr_scheduler_type:
        cmd += ["--lr_scheduler_type", t.lr_scheduler_type]
    if t.lr_scheduler_args:
        cmd += ["--lr_scheduler_args"] + _split_cli_args(t.lr_scheduler_args)
    if t.lr_scheduler_timescale is not None:
        cmd += ["--lr_scheduler_timescale", str(t.lr_scheduler_timescale)]

    # Schedule — slider override for steps
    cmd += ["--max_train_steps", str(s.max_train_steps)]
    if t.seed is not None:
        cmd += ["--seed", str(t.seed)]

    # Timestep / sigma distribution — slider reads these via getattr in its loop.
    # Excludes timestep_sampling/discrete_flow_shift/weighting_scheme (slider hardcodes
    # shifted_logit_normal sampling) and guidance_scale (slider uses its own guidance_strength).
    # --logit_mean is intentionally NOT forwarded: it belongs to the standard
    # logit_normal weighting scheme. The slider's shifted_logit_normal sampler takes
    # its mean from the per-sequence-length shift (or --shifted_logit_shift), so
    # logit_mean would be inert for sliders. --shifted_logit_shift is the equivalent.
    if t.logit_std is not None:
        cmd += ["--logit_std", str(t.logit_std)]
    if t.min_timestep is not None:
        cmd += ["--min_timestep", str(t.min_timestep)]
    if t.max_timestep is not None:
        cmd += ["--max_timestep", str(t.max_timestep)]
    if t.shifted_logit_mode:
        cmd += ["--shifted_logit_mode", t.shifted_logit_mode]
    if t.shifted_logit_eps != 1e-3:
        cmd += ["--shifted_logit_eps", str(t.shifted_logit_eps)]
    if t.shifted_logit_uniform_prob != 0.1:
        cmd += ["--shifted_logit_uniform_prob", str(t.shifted_logit_uniform_prob)]
    if t.shifted_logit_shift is not None:
        cmd += ["--shifted_logit_shift", str(t.shifted_logit_shift)]
    if t.shifted_logit_clamp_auto_shift:
        cmd.append("--shifted_logit_clamp_auto_shift")
    if t.shifted_logit_min_shift != 0.95:
        cmd += ["--shifted_logit_min_shift", str(t.shifted_logit_min_shift)]
    if t.shifted_logit_max_shift != 2.05:
        cmd += ["--shifted_logit_max_shift", str(t.shifted_logit_max_shift)]

    # Memory — from training config
    if t.blocks_to_swap is not None:
        cmd += ["--blocks_to_swap", str(t.blocks_to_swap)]
    if t.gradient_checkpointing:
        cmd.append("--gradient_checkpointing")
    if t.use_pinned_memory_for_block_swap:
        cmd.append("--use_pinned_memory_for_block_swap")
    _append_h2d_block_swap_args(cmd, t)

    # Compile / dynamo — from training config
    if t.compile:
        cmd.append("--compile")
        if t.compile_backend:
            cmd += ["--compile_backend", t.compile_backend]
        if t.compile_mode:
            cmd += ["--compile_mode", t.compile_mode]
        inductor_config = getattr(t, "inductor_config", "")
        if inductor_config:
            tokens = [tok for tok in inductor_config.replace(",", " ").split() if tok]
            if tokens:
                cmd += ["--inductor_config", *tokens]
        compile_dynamic = _compile_dynamic_value(t.compile_dynamic)
        if compile_dynamic:
            cmd += ["--compile_dynamic", compile_dynamic]
        if t.compile_fullgraph:
            cmd.append("--compile_fullgraph")
        if t.compile_cache_size_limit is not None:
            cmd += ["--compile_cache_size_limit", str(t.compile_cache_size_limit)]
    if t.dynamo_backend != "NO":
        cmd += ["--dynamo_backend", t.dynamo_backend]
        if t.dynamo_mode:
            cmd += ["--dynamo_mode", t.dynamo_mode]
        if t.dynamo_fullgraph:
            cmd.append("--dynamo_fullgraph")
        if t.dynamo_dynamic:
            cmd.append("--dynamo_dynamic")

    # CUDA performance — from training config
    if t.cuda_allow_tf32:
        cmd.append("--cuda_allow_tf32")
    if t.cuda_cudnn_benchmark:
        cmd.append("--cuda_cudnn_benchmark")
    if t.cuda_memory_fraction is not None:
        cmd += ["--cuda_memory_fraction", str(t.cuda_memory_fraction)]

    # Output — dir from training, name from slider
    cmd += ["--output_dir", _effective_output_dir(t.output_dir)]
    if s.output_name:
        cmd += ["--output_name", s.output_name]
    if t.save_every_n_steps:
        cmd += ["--save_every_n_steps", str(t.save_every_n_steps)]
    if t.save_last_n_checkpoints is not None:
        cmd += ["--save_last_n_checkpoints", str(t.save_last_n_checkpoints)]
    if t.save_state:
        cmd.append("--save_state")
    if t.save_state_on_train_end:
        cmd.append("--save_state_on_train_end")
    if (t.save_state or t.save_state_on_train_end) and t.save_state_mode != "full":
        cmd += ["--save_state_mode", t.save_state_mode]
    _append_resume_args(cmd, config, t)
    if t.reset_optimizer:
        cmd.append("--reset_optimizer")
    if t.reset_optimizer_params:
        cmd.append("--reset_optimizer_params")
    # Model metadata — embedded in saved safetensors, useful for distribution
    if t.metadata_title:
        cmd += ["--metadata_title", t.metadata_title]
    if t.metadata_author:
        cmd += ["--metadata_author", t.metadata_author]
    if t.metadata_description:
        cmd += ["--metadata_description", t.metadata_description]
    if t.metadata_license:
        cmd += ["--metadata_license", t.metadata_license]
    if t.metadata_tags:
        cmd += ["--metadata_tags", t.metadata_tags]
    if t.metadata_reso:
        cmd += ["--metadata_reso", t.metadata_reso]
    if t.metadata_arch:
        cmd += ["--metadata_arch", t.metadata_arch]

    # Sampling — inherited from training config (same pattern as build_training_cmd)
    sample_prompts = _effective_training_sample_prompts(config)
    if t.sample_every_n_steps:
        cmd += ["--sample_every_n_steps", str(t.sample_every_n_steps)]
    if t.sample_every_n_epochs:
        cmd += ["--sample_every_n_epochs", str(t.sample_every_n_epochs)]
    if sample_prompts:
        cmd += ["--sample_prompts", sample_prompts]
    if t.sample_at_first:
        cmd.append("--sample_at_first")
    cmd += ["--sample_sampling_preset", t.sample_sampling_preset]
    if t.sample_sigma_schedule != "auto":
        cmd += ["--sample_sigma_schedule", t.sample_sigma_schedule]
    if t.sample_sampler != "auto":
        cmd += ["--sample_sampler", t.sample_sampler]
    if t.sample_use_default_negative_prompt is True:
        cmd.append("--sample_use_default_negative_prompt")
    elif t.sample_use_default_negative_prompt is False:
        cmd.append("--no-sample_use_default_negative_prompt")
    if t.sample_with_offloading:
        cmd.append("--sample_with_offloading")
    _append_optional(cmd, "--height", t.height)
    _append_optional(cmd, "--width", t.width)
    _append_optional(cmd, "--sample_num_frames", t.sample_num_frames)
    _append_optional(cmd, "--video_cfg_scale", t.video_cfg_scale)

    # Logging — inherited from training config (same pattern as build_training_cmd)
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
    if t.save_checkpoint_metadata:
        cmd.append("--save_checkpoint_metadata")
    if t.no_metadata:
        cmd.append("--no_metadata")
    if t.no_convert_to_comfy:
        cmd.append("--no_convert_to_comfy")
    if not t.save_original_lora:
        cmd.append("--no_save_original_lora")

    cmd += _split_cli_args(s.extra_args)
    return cmd


def _rl_common_model_args(config: ProjectConfig) -> list[str]:
    """Model + LoRA + memory args shared by both RL phases (inherited from training config).

    Mirrors the slider builder: RL is a standalone driver that reuses the supervised
    setup, so model/precision/network/memory all come from ``config.training``.
    """
    t = config.training
    ltx2_checkpoint = _effective_ltx2_checkpoint(config, t.ltx2_checkpoint)
    gemma_safetensors = _effective_gemma_safetensors(config, t.gemma_safetensors, t.gemma_root)
    gemma_root = _effective_gemma_root(config, t.gemma_root, gemma_safetensors)
    network_module = _effective_training_network_module(t)
    network_args_parts = _training_network_args_parts(t)

    args: list[str] = ["--ltx2_checkpoint", ltx2_checkpoint]
    if gemma_root:
        args += ["--gemma_root", gemma_root]
    if gemma_safetensors:
        args += ["--gemma_safetensors", gemma_safetensors]
    if t.ltx2_mode:
        args += ["--ltx2_mode", t.ltx2_mode]
    args += ["--network_module", network_module]
    if t.network_dim is not None:
        args += ["--network_dim", str(t.network_dim)]
    if t.network_alpha != 1:
        args += ["--network_alpha", str(t.network_alpha)]
    if t.lora_target_preset:
        args += ["--lora_target_preset", t.lora_target_preset]
    if network_args_parts:
        args += ["--network_args"] + network_args_parts
    # warm-start LoRA: Phase A `old` snapshot; Phase B `default`==`old` snapshot (the cache invariant)
    if t.network_weights:
        args += ["--network_weights", t.network_weights]
    if t.fp8_base:
        args.append("--fp8_base")
    if t.fp8_scaled:
        args.append("--fp8_scaled")
    if getattr(t, "fp8_keep_blocks", ""):
        args += ["--fp8_keep_blocks", t.fp8_keep_blocks]
    if t.flash_attn:
        args.append("--flash_attn")
    if t.gemma_load_in_8bit:
        args.append("--gemma_load_in_8bit")
    if t.gemma_load_in_4bit:
        args.append("--gemma_load_in_4bit")
    if t.gemma_fp8_weight_offload:
        args.append("--gemma_fp8_weight_offload")
    else:
        args.append("--no-gemma_fp8_weight_offload")
    if t.blocks_to_swap is not None:
        args += ["--blocks_to_swap", str(t.blocks_to_swap)]
    if t.use_pinned_memory_for_block_swap:
        args.append("--use_pinned_memory_for_block_swap")
    _append_h2d_block_swap_args(args, t)
    if t.gradient_checkpointing:
        args.append("--gradient_checkpointing")
    if t.seed is not None:
        args += ["--seed", str(t.seed)]
    return args


def _rl_sample_dim_args(rl) -> list[str]:
    """Sample-dimension flags shared by Phase A and Phase B (online)."""
    args: list[str] = []
    if rl.sample_width != 768:
        args += ["--sample_width", str(rl.sample_width)]
    if rl.sample_height != 512:
        args += ["--sample_height", str(rl.sample_height)]
    if rl.sample_frames != 49:
        args += ["--sample_frames", str(rl.sample_frames)]
    if rl.sample_cfg != 1.0:
        args += ["--sample_cfg", str(rl.sample_cfg)]
    if rl.sample_steps != 20:
        args += ["--sample_steps", str(rl.sample_steps)]
    return args


def _rl_reward_args(rl) -> list[str]:
    """Reward-spec flags shared by both phases."""
    args = ["--reward_fn", rl.reward_fn]
    reward_args_parts = _split_cli_args(rl.reward_args)
    if reward_args_parts:
        args += ["--reward_args"] + reward_args_parts
    plugin_parts = _split_cli_args(getattr(rl, "reward_plugins", ""))
    if plugin_parts:
        args += ["--reward_plugins"] + plugin_parts
    return args


def build_rl_cache_rollouts_cmd(config: ProjectConfig) -> list[str]:
    """Build CLI args for ltx2_cache_rollouts.py (RL Phase A: rollout generation + scoring)."""
    from ..command_builder import _find_script

    rl = config.rl
    cmd = [
        sys.executable,
        "-u",
        _find_script("ltx2_cache_rollouts.py"),
    ]
    cmd += _rl_common_model_args(config)
    cmd += ["--rl_rollout_cache", rl.rl_rollout_cache]
    cmd += ["--rl_prompts", rl.rl_prompts]
    cmd += _rl_reward_args(rl)
    cmd += ["--rl_group_size", str(rl.rl_group_size)]
    cmd += _rl_sample_dim_args(rl)
    if rl.rl_save_old_lora:
        cmd += ["--rl_save_old_lora", rl.rl_save_old_lora]
    # ppo (trajectory-faithful DDPO) needs the SDE sampler so the per-step trajectory is cached.
    if getattr(rl, "rl_loss", "nft") == "ppo":
        cmd += ["--rl_sde_sampler"]
        if rl.rl_sde_eta != 1.0:
            cmd += ["--rl_sde_eta", str(rl.rl_sde_eta)]
    cmd += _split_cli_args(rl.extra_args)
    return cmd


def build_rl_train_cmd(config: ProjectConfig) -> list[str]:
    """Build CLI args for ltx2_train_rl.py (RL Phase B: NFT cache-replay / online loop).

    Mirrors the slider builder: optimizer + schedule + output inherit from the training
    config, RL-specific values come from ``config.rl``.
    """
    from ..command_builder import _find_script

    rl = config.rl
    t = config.training
    cmd = _accelerate_launch_prefix(t.mixed_precision, rl.accelerate_extra_args)
    cmd.append(_find_script("ltx2_train_rl.py"))
    cmd += _rl_common_model_args(config)

    # Optimizer — from training config
    cmd += ["--learning_rate", str(t.learning_rate)]
    if t.optimizer_type:
        cmd += ["--optimizer_type", t.optimizer_type]
    if t.optimizer_args:
        cmd += ["--optimizer_args"] + _split_cli_args(t.optimizer_args)
    cmd += ["--lr_scheduler", t.lr_scheduler]
    if t.lr_warmup_steps:
        cmd += ["--lr_warmup_steps", str(t.lr_warmup_steps)]
    cmd += ["--max_grad_norm", str(t.max_grad_norm)]

    rl_loss = getattr(rl, "rl_loss", "nft") or "nft"
    _refl = rl_loss == "refl"

    # Rollout source: refl always generates inline (differentiable backprop straight through the
    # sampler — there is no cache to replay); the policy-gradient rules use offline cache replay
    # (default) or inline online generation.
    if rl.online or _refl:
        if not _refl:
            cmd.append("--rl_online")
        if rl.rl_prompts:
            cmd += ["--rl_prompts", rl.rl_prompts]
        cmd += _rl_reward_args(rl)
        cmd += ["--rl_group_size", str(rl.rl_group_size)]
        cmd += _rl_sample_dim_args(rl)
        if rl.rl_dump_cache and not _refl:
            cmd += ["--rl_dump_cache", rl.rl_dump_cache]
    else:
        cmd += ["--rl_rollout_cache", rl.rl_rollout_cache]

    # Update rule + its hyperparameters (default nft is implicit, so emit only when switched)
    if rl_loss != "nft":
        cmd += ["--rl_loss", rl_loss]
    if rl_loss == "rwr" and rl.rwr_temperature != 1.0:
        cmd += ["--rwr_temperature", str(rl.rwr_temperature)]
    if rl_loss == "dpo" and rl.dpo_beta != 5.0:
        cmd += ["--dpo_beta", str(rl.dpo_beta)]
    if _refl:
        # Differentiable-reward backprop: online-only; --nft_kl_beta weights reference-x0 MSE.
        if rl.refl_grad_steps != 1:
            cmd += ["--refl_grad_steps", str(rl.refl_grad_steps)]
        if rl.refl_renoise_samples != 1:
            cmd += ["--refl_renoise_samples", str(rl.refl_renoise_samples)]
        if rl.refl_reward_weight != 1.0:
            cmd += ["--refl_reward_weight", str(rl.refl_reward_weight)]
        if rl.refl_av:
            cmd += ["--refl_av"]
    if rl_loss == "ppo":
        # ppo is trajectory-faithful DDPO: needs the SDE-sampled trajectory (Phase A
        # --rl_sde_sampler for offline; the same flag on inline generation for online).
        if rl.online:
            cmd += ["--rl_sde_sampler"]
        if rl.ppo_clip_eps != 0.2:
            cmd += ["--ppo_clip_eps", str(rl.ppo_clip_eps)]
        if rl.rl_sde_eta != 1.0:
            cmd += ["--rl_sde_eta", str(rl.rl_sde_eta)]

    # NFT loss coefficients
    if rl.nft_beta_mix != 1.0:
        cmd += ["--nft_beta_mix", str(rl.nft_beta_mix)]
    if rl.nft_kl_beta != 1e-4:
        cmd += ["--nft_kl_beta", str(rl.nft_kl_beta)]
    if rl.nft_adv_clip_max != 5.0:
        cmd += ["--nft_adv_clip_max", str(rl.nft_adv_clip_max)]

    # Loop schedule
    if rl.rl_timesteps_per_sample != 1:
        cmd += ["--rl_timesteps_per_sample", str(rl.rl_timesteps_per_sample)]
    if rl.rl_max_steps != 0:
        cmd += ["--rl_max_steps", str(rl.rl_max_steps)]
    if rl.rl_decay_type != 1:
        cmd += ["--rl_decay_type", str(rl.rl_decay_type)]
    if rl.rl_log_vram:
        cmd.append("--rl_log_vram")

    # Output — dir from training, name from RL
    cmd += ["--output_dir", _effective_output_dir(t.output_dir)]
    if rl.output_name:
        cmd += ["--output_name", rl.output_name]

    cmd += _split_cli_args(rl.extra_args)
    return cmd


def build_cache_dino_cmd(config: ProjectConfig) -> list[str]:
    """Build CLI args for ltx2_cache_dino_features.py."""
    from ..command_builder import _find_script

    toml_path = export_dataset_toml(config)
    c = config.caching
    t = config.training

    cmd = [
        sys.executable,
        "-u",
        _find_script("ltx2_cache_dino_features.py"),
        "--dataset_config",
        str(toml_path),
        "--dino_model",
        t.crepa_dino_model,  # Use training model setting, not caching
        "--dino_batch_size",
        str(c.dino_batch_size),
    ]

    if c.device:
        cmd += ["--device", c.device]
    if c.dino_repo_path:
        cmd += ["--dino_repo_path", c.dino_repo_path]
    if c.torch_hub_dir:
        cmd += ["--torch_hub_dir", c.torch_hub_dir]
    if c.skip_existing:
        cmd.append("--skip_existing")
    if c.atomic_cache_writes:
        cmd.append("--atomic_cache_writes")

    cmd += _split_cli_args(c.cache_dino_extra_args)
    return cmd
