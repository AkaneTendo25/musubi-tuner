"""Pydantic v2 models for GUI dashboard project configuration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from musubi_tuner.gui_dashboard.cli_defaults import (
    get_ltx2_training_network_module_default,
    get_ltx2_training_output_dir_default,
)
from musubi_tuner.model_defaults import default_gemma_root_path, default_ltx2_checkpoint_path

logger = logging.getLogger(__name__)

SamplingPreset = Literal["legacy", "defaults", "ltx20", "ltx23", "ltx23_hq", "distilled_two_stage"]
SampleSigmaSchedule = Literal["auto", "ltx", "ltx_latent", "ltx23_distilled"]
SampleSampler = Literal["auto", "euler", "res_2s"]
LTX2BoundaryCodec = Literal["none", "int8", "int4"]
LTX2RemoteActivationCodec = Literal["none", "int8", "int4", "aq-int8", "aq-int4"]
LTX2RemoteAqKeyMode = Literal["sample", "sample_timestep", "sample_timestep_noise", "off"]
LTX2RemoteTrainableScope = Literal["auto", "lora", "blocks"]

ConditioningType = Literal["first_frame", "spatial_crop", "inpaint", "extend", "reference"]


class ConditioningCondition(BaseModel):
    """One composable conditioning entry (a [[video.conditions]] / [[audio.conditions]] recipe row).

    Only the keys relevant to ``type`` are serialized; ``probability=None`` means "use the feature
    default". Audio supports extend / inpaint / reference only (validated by the trainer on launch).
    """

    model_config = ConfigDict(extra="ignore")
    type: ConditioningType = "first_frame"
    probability: Optional[float] = None  # all types (None -> feature default)
    invert: bool = False  # spatial_crop / inpaint
    threshold: float = 0.5  # inpaint
    prefix: int = 0  # extend
    suffix: int = 0  # extend
    prefix_p: Optional[float] = None  # extend (independent per-side draw)
    suffix_p: Optional[float] = None  # extend


class ConditioningModality(BaseModel):
    """A [video] / [audio] recipe block: a list of conditions and whether the modality is generated."""

    model_config = ConfigDict(extra="ignore")
    is_generated: bool = True  # false freezes this modality (directional a2v / v2a)
    conditions: list[ConditioningCondition] = Field(default_factory=list)


class ConditioningRecipe(BaseModel):
    """Structured composable-conditioning recipe built in the GUI; serialized to a TOML recipe and
    passed as --ltx2_conditioning_config. Inactive (no command change) unless ``enabled`` with at least
    one condition or a frozen modality."""

    model_config = ConfigDict(extra="ignore")
    enabled: bool = False
    per_sample_loss: Literal["auto", "on", "off"] = "auto"
    video: ConditioningModality = Field(default_factory=ConditioningModality)
    audio: ConditioningModality = Field(default_factory=ConditioningModality)


class GeneralConfig(BaseModel):
    enable_bucket: bool = True
    bucket_no_upscale: bool = True


class DatasetEntry(BaseModel):
    type: Literal["video", "image", "audio"] = "video"
    directory: str = ""
    cache_directory: str = ""
    latent_cache_directory: str = ""
    reference_cache_directory: str = ""
    extra_reference_cache_directories: str = ""
    reference_frames: Optional[int] = None
    reference_audio_cache_directory: str = ""
    extra_reference_audio_cache_directories: str = ""
    control_directory: str = ""
    extra_control_directories: str = ""
    reference_audio_directory: str = ""
    extra_reference_audio_directories: str = ""
    loss_mask_directory: str = ""
    default_loss_mask_path: str = ""
    loss_mask_use_alpha: bool = False
    loss_mask_invert: bool = False
    # Latent guides (directory-based, one guide of each type per item)
    latent_idx_guide_directory: str = ""
    latent_idx_guide_cache_directory: str = ""
    latent_idx_guide_frame_idx: int = 0
    latent_idx_guide_strength: float = 1.0
    keyframe_guide_directory: str = ""
    keyframe_guide_cache_directory: str = ""
    keyframe_guide_frame_idx: int = -1
    keyframe_guide_strength: float = 1.0
    # Multi-keyframe extras (semicolon-separated to keep the project JSON flat).
    # Each list must have the same number of entries; first entry corresponds to
    # the first extra keyframe. Empty falls back to single-keyframe behavior.
    keyframe_guide_extra_directories: str = ""
    keyframe_guide_extra_cache_directories: str = ""
    keyframe_guide_extra_frame_idxs: str = ""
    keyframe_guide_extra_strengths: str = ""
    jsonl_file: str = ""
    resolution_w: int = 768
    resolution_h: int = 512
    batch_size: int = 1
    num_repeats: int = 1
    caption_extension: str = ".txt"
    caption_field: str = ""
    # video-specific
    target_frames: int = 33
    frame_extraction: Literal["head", "chunk", "slide", "uniform", "full"] = "head"
    frame_sample: Optional[int] = None
    max_frames: Optional[int] = None
    frame_stride: Optional[int] = None
    source_fps: Optional[float] = None
    target_fps: Optional[float] = None
    # MiniMax H3 dataset controls. They are ignored by non-H3 builders.
    h3_target_modalities: Literal["av", "video", "audio"] = "av"
    h3_image_frame_count: Optional[int] = None
    fp_1f_clean_indices: Optional[list[int]] = None
    fp_1f_target_index: Optional[int] = None
    fp_1f_target_indices: Optional[list[StrictInt]] = None
    multiple_target: bool = False
    qwen_control_directory: str = ""
    source_image_directory: str = ""
    source_video_directory: str = ""
    source_audio_directory: str = ""
    source_video_audio_embedded: bool = False
    source_video_audio_paired: bool = False
    source_video_audio_mode: Literal["", "video", "av", "audio"] = ""
    source_reference_modality: Literal["", "av", "video", "audio"] = ""
    source_reference_modalities: str = ""
    # Comma-separated indices into the ordered source-reference bundle.
    aligned_guide_indices: str = ""
    control_modality: Literal["", "av", "video", "audio"] = ""
    control_modalities: str = ""
    control_modality_probability_av: Optional[float] = None
    control_modality_probability_video: Optional[float] = None
    control_modality_probability_audio: Optional[float] = None
    # Authored observed region for --h3_mask_mode dataset. Video/image targets only.
    conditioning_mask_directory: str = ""


class DatasetConfig(BaseModel):
    general: GeneralConfig = Field(default_factory=GeneralConfig)
    datasets: list[DatasetEntry] = Field(default_factory=list)
    validation_datasets: list[DatasetEntry] = Field(default_factory=list)


class CachingConfig(BaseModel):
    model_type: Literal["ltx2", "minimax_h3"] = "minimax_h3"
    ltx2_checkpoint: str = ""
    h3_model: str = ""
    h3_video_vae: str = ""
    h3_audio_vae: str = ""
    h3_text_encoder: str = ""
    h3_tokenizer: str = ""
    h3_task: Literal["t2va", "i2va", "fl2va", "l2va", "ref2va", "ref2va_omni"] = "t2va"
    h3_text_encoder_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    h3_text_encoder_quantization: Literal["none", "int8", "nf4", "nvfp4", "nvfp4_awq"] = "none"
    h3_text_encoder_blocks_to_stream: int = 0
    h3_nvfp4_scaled_mm: bool = False
    h3_text_visual_max_pixels: int = 0
    h3_text_visual_max_tokens: int = 0
    h3_image_mode: Literal["none", "first", "first_last"] = "none"
    h3_image_frame_count: Optional[int] = None
    h3_one_frame: bool = False
    h3_cache_guidance_empty: bool = False
    h3_dop_trigger: str = ""
    h3_dop_class_prompt: str = ""
    h3_dop_caption_mode: Literal["class", "bare"] = "class"
    h3_reference_image_short_edge: int = 2048
    h3_reference_image_size_mode: Literal["short_edge", "target_area"] = "short_edge"
    h3_reference_image_max_pixels: int = 0
    h3_reference_video_short_edge: int = 768
    h3_reference_video_max_pixels: int = 1032192
    h3_reference_video_fps: float = 0.0
    h3_video_vae_chunk_cache_dir: str = ""
    h3_loss_mask_pooling: Literal["max", "average", "nearest"] = "max"
    h3_max_caption_tokens: int = 0
    h3_keyframe_visuals: str = ""
    h3_teacher_conditions: Literal["", "first,last", "ref", "subject_ref"] = ""
    h3_reference_route: Literal["dual", "qwen_image_only", "dit_latent_only", "text_only"] = "dual"
    h3_qwen_control_dropout: bool = False
    h3_num_shards: int = 1
    h3_shard_index: int = 0
    cache_batch_size: Optional[int] = None
    gemma_root: str = ""
    gemma_safetensors: str = ""
    ltx2_text_encoder_checkpoint: str = ""
    ltx2_mode: Literal["video", "av", "audio"] = "video"
    vae_dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None
    latent_cache_dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None
    device: Optional[str] = None
    skip_existing: bool = False
    faster_check: bool = False
    faster_check_samples: int = 8
    debug_mode: Literal["image", "console", "video"] | None = None
    console_width: int = 80
    console_back: str | None = None
    console_num_images: int | None = None
    disable_cudnn_backend: bool = False
    atomic_cache_writes: bool = False
    keep_cache: bool = False
    num_workers: Optional[int] = None
    cache_distributed: bool = False
    cpu_staged_checkpoint_loading: bool = False
    # Video decode backend (opt-in; blank/pyav keeps the original decode path)
    video_decode_backend: Optional[Literal["pyav", "decord", "torchcodec"]] = None
    video_decode_device: Optional[Literal["cpu", "cuda"]] = None
    # VAE tiling
    vae_chunk_size: Optional[int] = None
    vae_spatial_tile_size: Optional[int] = None
    vae_spatial_tile_overlap: Optional[int] = None
    vae_temporal_tile_size: Optional[int] = None
    vae_temporal_tile_overlap: Optional[int] = None
    # Gemma quantization
    mixed_precision: Literal["no", "fp16", "bf16"] = "no"
    gemma_load_in_8bit: bool = False
    gemma_load_in_4bit: bool = False
    gemma_bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    gemma_bnb_4bit_disable_double_quant: bool = False
    gemma_bnb_4bit_compute_dtype: Literal["auto", "fp16", "bf16", "fp32"] = "auto"
    gemma_fp8_weight_offload: bool = True
    # Text encoder precaching
    precache_sample_prompts: bool = False
    sample_prompts: str = ""
    sample_prompts_cache: str = ""
    precache_preservation_prompts: bool = False
    preservation_prompts_cache: str = ""
    # VAE I2V latent precaching
    precache_sample_latents: bool = False
    sample_latents_cache: str = ""
    blank_preservation: bool = False
    dop: bool = False
    dop_class_prompt: str = ""
    dop_mode: Literal["fixed", "caption_replace"] = "fixed"
    dop_trigger: str = ""
    dop_replacements: str = ""
    dop_prompt_bank: str = ""
    dop_args: str = ""
    # Reference (V2V)
    reference_frames: int = 1
    reference_downscale: int = 1
    reference_temporal_scale: int = 1
    # Audio
    ltx2_audio_source: Literal["video", "audio_files"] = "video"
    ltx2_audio_dir: str = ""
    ltx2_audio_ext: str = ".wav"
    ltx2_audio_dtype: Optional[str] = None
    preserve_audio_timing: bool = False
    audio_video_latent_channels: Optional[int] = None
    audio_video_latent_dtype: Optional[str] = None
    audio_only_target_resolution: Optional[int] = None
    audio_only_target_fps: Optional[float] = None
    audio_only_sequence_resolution: int = 64
    # DINOv2 feature caching (for CREPA dino mode - model selection in training.crepa_dino_model)
    dino_batch_size: int = 16
    dino_repo_path: str = ""
    torch_hub_dir: str = ""
    # Connector LoRA
    cache_before_connector: bool = False
    # Dataset manifest
    save_dataset_manifest: str = ""
    # Cache preview / verification
    cache_preview_input: str = ""
    cache_preview_output: str = ""
    cache_preview_decode: bool = False
    cache_preview_stats: bool = True
    cache_preview_fail_on_error: bool = True
    cache_preview_check_source: bool = True
    cache_preview_require_companions: str = ""
    cache_preview_av_duration_tolerance: float = 0.05
    cache_preview_limit: Optional[int] = None
    cache_preview_device: Literal["auto", "cpu", "cuda"] = "auto"
    cache_preview_dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None
    cache_preview_fps: float = 25.0
    # Raw CLI passthroughs, scoped to the individual cache commands.
    cache_latents_extra_args: str = ""
    cache_text_extra_args: str = ""
    cache_dino_extra_args: str = ""


class TrainingConfig(BaseModel):
    # Model
    model_type: Literal["ltx2", "minimax_h3"] = "minimax_h3"
    ltx2_checkpoint: str = ""
    h3_model: str = ""
    h3_training_type: Literal["lora", "learned_context", "slider"] = "lora"
    h3_training_mode: Literal["fl2va", "ref2va", "ref2va_omni"] = "fl2va"
    h3_one_frame: bool = False
    resume_as_new_shard: bool = False
    # None leaves the option absent. The H3 trainer distinguishes omitted and explicit defaults.
    h3_reference_route: Optional[Literal["dual", "qwen_image_only", "dit_latent_only", "text_only"]] = None
    h3_ref_visual_token_compress_mode: Literal["merge", "drop"] = "merge"
    h3_ref_visual_token_keep_ratio: float = Field(default=1.0, strict=True, gt=0, le=1)
    h3_ref_qwen_visual_keep_ratio: Optional[float] = Field(default=None, strict=True, gt=0, le=1)
    h3_ref_vae_visual_keep_ratio: Optional[float] = Field(default=None, strict=True, gt=0, le=1)
    h3_target_noise_coupling: Optional[Literal["independent", "shared"]] = None
    h3_image_timestep_sampling: Optional[
        Literal["auto", "inherit", "sigma", "uniform", "sigmoid", "shift", "logsnr", "krea2_shift"]
    ] = None
    h3_learned_context_init: str = ""
    h3_learned_context_init_prompt: str = ""
    h3_learned_context_composition: Literal["prepend", "replace"] = "prepend"
    h3_learned_context_learning_rate: float = 1e-4
    h3_loss_balance: Literal["token", "modality"] = "modality"
    h3_video_loss_weight: float = 1.0
    h3_audio_loss_weight: float = 1.0
    h3_spatial_density_jitter: float = 0.0
    h3_shift_video: float = 12.0
    h3_shift_audio: float = 3.0
    h3_sigma_sqrt_max_weight: float = 10.0
    h3_frame_sigma_jitter: float = 0.0
    h3_batched_microbatch: bool = False
    h3_timestep_focus_min: float = 0.4
    h3_timestep_focus_max: float = 0.8
    h3_timestep_focus_probability: float = 0.0
    h3_caption_dropout_rate: float = 0.0
    h3_observed_modality: Optional[Literal["video", "audio", "random"]] = None
    h3_image_flow_shift: Optional[float] = None
    h3_extension_video_frames: int = 0
    h3_extension_audio_latents: int = 0
    h3_extension_route: Literal["condition_rows", "per_row_sigma"] = "condition_rows"
    h3_extension_probability: float = 1.0
    h3_keyframe_anchors: str = ""
    h3_keyframe_random_count: int = 0
    h3_guide_specs: str = ""
    h3_mask_mode: Literal["off", "box", "border", "segment", "dataset"] = "off"
    h3_mask_audio: bool = False
    h3_mask_min_fraction: float = 0.25
    h3_mask_max_fraction: float = 0.75
    h3_mask_probability: float = 1.0
    reference_image_short_edge: int = 2048
    reference_image_size_mode: Literal["short_edge", "target_area"] = "short_edge"
    reference_image_max_pixels: int = 0
    reference_video_short_edge: int = 768
    reference_video_max_pixels: int = 1032192
    h3_guidance_distillation_scale: Optional[float] = None
    h3_guidance_scale_range: Optional[str] = None
    h3_guidance_distillation_probability: float = 1.0
    h3_guidance_loss_form: Literal["normalized", "contrastive"] = "normalized"
    h3_guidance_loss_schedule: Literal["sigma", "constant"] = "sigma"
    h3_guidance_null_source: Literal["live", "frozen"] = "live"
    h3_null_anchor_reuse_empty: bool = False
    h3_null_anchor_shared_draws: bool = False
    h3_guidance_cfg_zero: bool = False
    h3_fuse_frozen_teachers: bool = False
    h3_base_preservation_loss_weight: float = 0.0
    h3_base_preservation_probability: float = 1.0
    h3_audio_preservation_loss_weight: float = 0.0
    h3_audio_preservation_probability: float = 1.0
    h3_audio_preservation_frames: int = 56
    h3_soar_weight: float = 0.0
    h3_soar_aux_points: int = 1
    h3_soar_rollout_steps: int = 20
    h3_teacher_matching: bool = False
    h3_teacher_conditions: Literal["first,last", "ref", "subject_ref"] = "first,last"
    h3_teacher_condition_sigma_min: float = 0.0
    h3_teacher_condition_sigma_max: float = 0.75
    h3_teacher_loss_mag_weight: float = 1.0
    h3_teacher_loss_dc_weight: float = 1.0
    h3_teacher_preservation_weight: float = 1.0
    h3_field_preservation_weight: float = 0.0
    h3_field_preservation_steps: int = 0
    h3_projection_scale: Optional[float] = None
    h3_repair_reference: Optional[Literal["empty", "caption"]] = None
    h3_repair_scale: Optional[str] = None
    h3_repair_reference_weight: float = 0.0
    h3_repair_null_anchor_weight: float = 0.0
    h3_repair_preservation_probability: float = 0.0
    h3_repair_caption_anchors: int = 4
    h3_repair_caption_probability: float = 1.0
    h3_repair_sigma_weight: Optional[str] = None
    h3_repair_target_multiplier: Optional[str] = None
    h3_reamplify_scale: Optional[str] = None
    h3_reamplify_after: int = 0
    h3_reamplify_probability: float = 1.0
    h3_dop_loss_weight: float = 0.0
    h3_dop_probability: float = 1.0
    h3_dop_trigger: str = ""
    h3_dop_class_prompt: str = ""
    h3_dop_caption_mode: Literal["class", "bare"] = "class"
    h3_two_teacher_weights: str = ""
    h3_two_teacher_multiplier: float = 1.0
    h3_two_teacher_loss_weight: float = 0.0
    h3_two_teacher_bare_weight: float = 1.0
    h3_two_teacher_data_weight: float = 0.0
    h3_two_teacher_sigma_min: float = 0.0
    h3_dop_sigma_min: float = 0.0
    h3_two_teacher_snapshot_step: int = 0
    h3_overlay_weights: str = ""
    h3_overlay_weights_multiplier: float = 1.0
    h3_overlay_training_only: bool = False
    h3_validate_without_overlay: bool = False
    h3_attn_auto_dispatch: bool = False
    h3_attn_autotune: bool = False
    h3_int8_attention: Literal["off", "aux", "train"] = "off"
    h3_attention_kernel: Literal["default", "sm120_fp8", "sm120_fp8_hadamard"] = "default"
    h3_lora_token_refiner: bool = False
    h3_fused_qk_norm_rope: Optional[bool] = None
    h3_fused_indexed_adaln: Optional[bool] = None
    h3_fused_swiglu: Optional[bool] = None
    h3_adaln_rank: Optional[int] = None
    h3_fp8_quantization_mode: Literal["block", "channel", "tensor"] = "block"
    h3_fp8_scaled_mm: bool = False
    h3_frozen_nvfp4: bool = False
    h3_frozen_nvfp4_file: str | None = None
    h3_frozen_nvfp4_compute: Literal["bf16", "mxfp8", "w4a4_mxfp8", "w4a4"] = "bf16"
    h3_convrot_int8_fused_bf16_dequant: bool = False
    h3_activation_offload_growth_mib: Literal[0, 4, 8] = 0
    h3_miowtion_predictor: Optional[str] = None
    h3_miowtion_backend: Literal["flex", "auto", "fa4"] = "flex"
    h3_convrot_int8: bool = False
    h3_convrot_int8_fwd: Literal["int8", "bf16"] = "int8"
    h3_convrot_int8_bwd: Literal["bf16", "int8"] = "bf16"
    h3_convrot_int8_lora_fused: bool = False
    h3_lora_fused_bf16: bool = False
    h3_lora_owned_2d: bool = False
    h3_gradient_checkpointing_blocks: Optional[int] = None
    h3_gradient_checkpointing_swapped: bool = False
    h3_gradient_checkpointing_cpu_offload_pin_memory: bool = False
    h3_reusable_activation_offload: bool = False
    h3_varlen_padding: bool = False
    h3_sample_keep_dit_resident: bool = False
    h3_async_sample_vae_device: str = ""
    h3_sample_vae_queue_dir: str = ""
    # Complete MiniMax H3 trainer option surface.
    h3_lora_targets: Optional[str] = None
    h3_audio_only_spatial_tokens: bool = False
    h3_loss_mask_normalization: Literal["weighted", "full"] = "weighted"
    h3_guidance_audio_scale: Optional[float] = None
    reference_video_fps: float = 0.0
    h3_reference_video_stride_rope: bool = False
    h3_max_caption_tokens: int = 0
    h3_qwen_control_dropout_rate: float = 0.0
    h3_cfg_consistency_weight: float = 0.0
    h3_cfg_consistency_probability: float = 1.0
    h3_cfg_consistency_video_scale: str = ""
    h3_cfg_consistency_audio_scale: str = ""
    h3_cfg_consistency_staged: bool = False
    h3_cfg_consistency_target: Literal["base_prompt", "velocity"] = "base_prompt"
    h3_cfg_consistency_normalize: Literal["inv_s", "none"] = "inv_s"
    h3_cfg_consistency_fm_weight: float = 1.0
    h3_cfg_consistency_empty_fm_weight: float = 0.0
    h3_cfg_consistency_detach_empty: bool = False
    h3_attn_vid_iso_weight: float = 0.0
    h3_attn_vid_iso_qkv_out_weights: str = "0.1,1.0,1.0,0.5"
    h3_attn_vid_iso_blocks: str = "0:10"
    h3_attn_vid_iso_max_tokens: int = 256
    h3_attn_vid_iso_out_mode: Literal["empty", "all"] = "empty"
    h3_attn_vid_iso_loss_mode: Literal["mse", "rms"] = "mse"
    h3_attn_vid_iso_empty_text_weight: float = 0.0
    h3_token_refiner_lr_scale: float = 1.0
    h3_lora_lr_multipliers: str = ""
    h3_log_step_telemetry: bool = False
    h3_lora_triton_up_add: bool = False
    h3_nan_guard: Literal[False] | None = None

    @field_validator("h3_nan_guard", mode="before")
    @classmethod
    def normalize_nan_guard(cls, value):
        # Legacy True omitted the switch, just like automatic mode.
        return None if value is True else value

    block_swap_pin_pool_blocks: int = 1
    h3_validation_field_probe: bool = False
    h3_validation_rollout_probe: int = 0
    h3_validation_rollout_stop: float = 0.5
    h3_profile_steps: int = 0
    h3_rollout_supervision: bool = False
    h3_rollout_teacher_config: Optional[str] = None
    h3_rollout_teacher_privilege: str = "auto"
    h3_rollout_probability: float = 0.5
    h3_rollout_steps: int = 2
    h3_rollout_window: int = 1
    h3_rollout_stop_shifted: bool = False
    h3_rollout_fused_teacher: bool = False
    h3_rollout_inactive_supervision: Literal["off", "teacher_velocity", "teacher_gap", "teacher_match"] = "off"
    h3_rollout_inactive_weight: float = 1.0
    h3_rollout_inactive_probability: float = 1.0
    h3_teacher_ema_decay: float = 0.0
    h3_rollout_teacher_match_sigma_max: float = 0.75
    h3_rollout_teacher_match_dc_weight: float = 1.0
    h3_rollout_teacher_match_mag_weight: float = 1.0
    h3_rollout_teacher_match_preservation_weight: float = 1.0
    h3_rollout_teacher_magnitude_weight: float = 1.0
    h3_rollout_field_floor: float = 0.0
    h3_guidance_scale_sigma_max: float = 1.0
    h3_validation_multipliers: str = ""
    h3_adapter_ema_decay: float = 0.0
    h3_validate_ema: bool = False
    h3_term_grad_every: int = 0
    h3_adapter_stats_every: int = 0
    h3_train_sigma_bins: bool = False
    h3_validation_bare_dataset_config: Optional[str] = None
    h3_validation_std: bool = False
    h3_adapter_prompt_only: bool = False
    h3_measured_variance_weighting: Optional[str] = None
    h3_measured_variance_weight_max: float = 4.0
    h3_rollout_stop_min: float = 0.0
    h3_rollout_prefix: Literal["student", "teacher"] = "student"
    h3_rollout_null_anchor_weight: float = 0.0
    h3_rollout_field_cap: float = 0.0
    h3_rollout_field_floor_direction: Literal["self", "teacher"] = "self"
    h3_rollout_field_floor_sigma_max: float = 1.0
    h3_rollout_field_floor_sigma_min: float = 0.0
    h3_guidance_null_anchor_weight_end: Optional[float] = None
    h3_guidance_null_anchor_weight: float = 0.0
    h3_guidance_null_anchor_probability: float = 1.0
    h3_guidance_null_anchor_sigma_min: float = 0.0
    h3_fused_trainable_adaln: bool = False
    h3_fused_elementwise: bool = False
    h3_compile_attention: Literal["inline", "auto", "opaque"] = "inline"
    h3_swiglu_chunk_rows: int = 0
    h3_checkpoint_keep: Literal["none", "attention", "qkv", "adaln", "mlp"] = "none"
    h3_attention_cache_blocks: int = Field(default=0, ge=0, le=50)
    h3_linear_cache_blocks: int = Field(default=0, ge=0, le=50)
    h3_linear_cache_dtype: Literal["bf16", "fp8"] = "bf16"
    h3_linear_cache_mode: Literal["out_fc2", "fc1", "ffn_out", "all"] = "ffn_out"
    h3_linear_cache_max_ram_gib: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    h3_base_weights_runtime_attach: bool = False
    h3_sparse_router: Optional[str] = None
    h3_sparse_exact_blocks: int = 64
    h3_sparse_temporal_radius: int = 2
    h3_sparse_data_path: Literal["packed", "mapped_int64"] = "packed"
    h3_sparse_teacher_loss_weight: float = 0.0
    h3_sparse_teacher_only: bool = False
    h3_sparse_teacher_eval_only: bool = False
    h3_sparse_teacher_budgets: str = ""
    h3_sparse_teacher_budget_offset: int = 0
    h3_block_sparse_kv_fraction: float = 0.0
    h3_block_sparse_threshold: float = 0.0
    h3_block_sparse_start_block: int = 0
    h3_block_sparse_block_shape: Optional[str] = None
    vae: str = ""
    gemma_root: str = ""
    gemma_safetensors: str = ""
    config_file: str = ""
    dataset_config: str = ""
    ltx2_mode: Literal["video", "av", "audio"] = "video"
    ltx_version: Literal["2.0", "2.3"] = "2.3"
    ltx_version_check_mode: Literal["off", "warn", "error"] = "warn"
    debug_dataset: bool = False
    fp8_base: bool = False
    fp8_scaled: bool = False
    fp8_keep_blocks: str = ""
    flash_attn: bool = False
    flash3: bool = False
    flash4: bool = False
    sdpa: bool = False
    cudnn_attn: bool = False
    sage_attn: bool = False
    xformers: bool = False
    h3_fused_backward_pass: bool = False
    h3_adafactor_triton: bool = False
    gemma_load_in_8bit: bool = False
    gemma_load_in_4bit: bool = False
    gemma_bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    gemma_bnb_4bit_disable_double_quant: bool = False
    gemma_bnb_use_local_rank: bool = False
    gemma_fp8_weight_offload: bool = True
    ltx2_audio_only_model: bool = False
    vae_dtype: Optional[str] = None

    # Quantization
    nf4_base: bool = False
    nf4_block_size: int = 32
    loftq_init: bool = False
    loftq_iters: int = 2
    fp8_w8a8: bool = False
    w8a8_mode: Literal["int8", "fp8"] = "int8"
    w8a8_backend: Optional[Literal["torch", "triton", "cutlass"]] = None
    int8_base: bool = False
    int8_base_dynamic: bool = False
    int8_convrot_base: bool = False
    int8_convrot_dynamic: bool = False
    int8_convrot_groupsize: str = "auto"
    int8_convrot_no_mse_clip: bool = False
    int8_convrot_quality_report: str = ""
    w4a4g4: bool = False
    w4a8: bool = False
    w4a4g8: bool = False
    w4a4g4_stabilizer_rank: int = 0
    w4a4g4_container: str = "auto"
    int4_convrot_groupsize: str = "auto"
    int4_convrot_no_mse_clip: bool = False
    int4_convrot_quality_report: str = ""
    int4_convrot_scale_refine_steps: int = 0
    int4_convrot_group_scales: int = 0
    int4_convrot_group_ratio_q8: bool = False
    int4_convrot_compare_group_scales: str = ""
    convrot_policy: str = ""
    int4_convrot_awq_calibration: bool = False
    int4_convrot_awq_scales: str = ""
    int4_convrot_awq_alpha: float = 0.25
    int4_convrot_activation_calibration_report: str = ""
    int4_convrot_activation_calibration_batches: int = 1
    int4_convrot_activation_calibration_regex: str = ""
    int4_convrot_activation_calibration_max_rows: int = 128
    int4_convrot_activation_calibration_max_layers: int = 0
    int4_convrot_activation_calibration_only: bool = False
    int8_fused_quant: bool = False
    awq_calibration: bool = False
    awq_alpha: float = 0.25
    awq_num_batches: int = 8
    quantize_device: Optional[str] = None

    # LoRA / Network
    network_module: Optional[str] = None
    network_dim: Optional[int] = None
    network_alpha: float = 1.0
    lora_target_preset: Literal[
        "t2v",
        "v2v",
        "video_sa",
        "video_sa_ff",
        "video_sa_ca_ff",
        "audio",
        "audio_v2a",
        "audio_ref_ic",
        "av_ic",
        "video_ref_only_av",
        "full",
        "lycoris",
    ] = "t2v"
    # A reference conditioning recipe normally derives the LoRA target preset from its strategy. Set this
    # true to override that and use lora_target_preset directly; the engine honors an explicit preset and
    # still derives the IC-LoRA strategy from the recipe.
    lora_target_preset_manual: bool = False
    network_args: str = ""
    network_weights: str = ""
    network_freeze_surplus_modules: bool = False
    network_dropout: Optional[float] = None
    scale_weight_norms: Optional[float] = None
    dim_from_weights: bool = False
    frozen_network_weights: str = ""
    frozen_network_multiplier: str = ""
    base_weights: str = ""
    base_weights_multiplier: str = ""
    lycoris_config: str = ""
    lycoris_algo: Literal["", "lora", "loha", "lokr", "locon", "ia3", "full"] = ""
    lycoris_factor: Optional[int] = None
    lycoris_conv_dim: Optional[int] = None
    lycoris_conv_alpha: Optional[float] = None
    lycoris_dropout: Optional[float] = None
    lycoris_quantized_base_check_mode: Literal["off", "warn", "error"] = "warn"
    init_lokr_norm: Optional[float] = None
    use_dora: bool = False
    use_dora_oft: bool = False
    use_oft: bool = False
    use_rslora: bool = False
    rank_dropout: Optional[float] = None
    module_dropout: Optional[float] = None
    adaptive_rank: bool = False
    adaptive_rank_target: Optional[int] = None
    adaptive_rank_min_rank: Optional[int] = None
    adaptive_rank_init_rank: Optional[int] = None
    adaptive_rank_quantile: Optional[float] = None
    adaptive_rank_weight: Optional[float] = None
    caption_dropout_rate: float = 0.0
    video_caption_dropout_rate: float = 0.0
    audio_caption_dropout_rate: float = 0.0
    train_connectors: bool = False
    save_original_lora: bool = True
    ic_lora_strategy: Literal["auto", "none", "v2v", "audio_ref_ic", "av_ic", "video_ref_only_av"] = "auto"
    ic_lora_ref_probability: float = 1.0
    av_cross_attention_mode: Literal["both", "a2v_only", "v2a_only", "none"] = "both"
    av_multi_ref: bool = False
    audio_ref_use_negative_positions: bool = False
    audio_ref_mask_cross_attention_to_reference: bool = False
    audio_ref_mask_reference_from_text_attention: bool = False
    audio_ref_identity_guidance_scale: float = 0.0
    av_bimodal_cfg: bool = False
    av_bimodal_scale: float = 3.0

    # Optimizer
    learning_rate: float = 2e-6
    optimizer_type: str = ""
    optimizer_args: str = ""
    lr_scheduler: str = "constant"
    lr_warmup_steps: int = 0
    lr_decay_steps: Optional[int] = 0
    lr_scheduler_num_cycles: Optional[int] = 1
    lr_scheduler_power: Optional[float] = 1.0
    lr_scheduler_min_lr_ratio: Optional[float] = None
    lr_scheduler_type: str = ""
    lr_scheduler_args: str = ""
    lr_scheduler_timescale: Optional[int] = None
    gradient_accumulation_steps: int = 1
    accumulation_group_by: Literal["none", "frames", "bucket", "dataset"] = "none"
    accumulation_group_remainder: Literal["drop", "pad", "allow_mixed"] = "drop"
    max_grad_norm: float = 1.0
    weight_noise_mode: Literal["none", "relative", "absolute"] = "none"
    weight_noise_scale: float = 0.01
    audio_lr: Optional[float] = None
    lr_args: str = ""
    lr_group_warmup_args: str = ""
    lr_group_scheduler_args: str = ""
    audio_dim: Optional[int] = None
    audio_alpha: Optional[float] = None
    video_rank_dropout: Optional[float] = None
    audio_rank_dropout: Optional[float] = None
    cross_modal_rank_dropout: Optional[float] = None
    video_module_dropout: Optional[float] = None
    audio_module_dropout: Optional[float] = None
    cross_modal_module_dropout: Optional[float] = None
    video_max_grad_norm: Optional[float] = None
    audio_max_grad_norm: Optional[float] = None
    cross_modal_max_grad_norm: Optional[float] = None
    video_weight_decay: Optional[float] = None
    audio_weight_decay: Optional[float] = None
    cross_modal_weight_decay: Optional[float] = None

    # Schedule
    max_train_steps: int = 1600
    max_train_epochs: Optional[int] = None
    timestep_sampling: str = "sigma"
    h3_timestep_sampling: Literal[
        "sigma",
        "uniform",
        "sigmoid",
        "shift",
        "flux_shift",
        "flux2_shift",
        "ideogram4_shift",
        "qwen_shift",
        "krea2_shift",
        "logsnr",
        "qinglong_flux",
        "qinglong_qwen",
    ] = "uniform"
    discrete_flow_shift: float = 1.0
    weighting_scheme: str = "none"
    seed: Optional[int] = None
    guidance_scale: Optional[float] = 1.0
    sigmoid_scale: Optional[float] = 1.0
    logit_mean: Optional[float] = 0.0
    logit_std: Optional[float] = 1.0
    mode_scale: Optional[float] = 1.29
    min_timestep: Optional[float] = None
    max_timestep: Optional[float] = None

    # Advanced timestep
    shifted_logit_mode: Optional[str] = None
    shifted_logit_eps: float = 1e-3
    shifted_logit_uniform_prob: float = 0.1
    shifted_logit_shift: Optional[float] = None
    shifted_logit_clamp_auto_shift: bool = False
    shifted_logit_min_shift: float = 0.95
    shifted_logit_max_shift: float = 2.05
    preserve_distribution_shape: bool = False
    num_timestep_buckets: Optional[int] = None
    show_timesteps: Optional[Literal["image", "console"]] = None
    log_timestep_distribution_tensorboard: bool = True
    log_timestep_distribution_interval: int = 100

    # Memory
    blocks_to_swap: Optional[int] = None
    gradient_checkpointing: bool = False
    gradient_checkpointing_cpu_offload: bool = False
    gradient_checkpointing_cpu_offload_dtype: Literal["none", "fp8_e4m3"] = "none"
    split_attn: bool = False
    split_attn_target: Optional[str] = None
    split_attn_mode: Optional[str] = None
    split_attn_chunk_size: Optional[int] = None
    blockwise_checkpointing: bool = False
    blocks_to_checkpoint: Optional[int] = None
    ltx2_fused_norm_rope: bool = False
    ltx2_fused_norm_rope_backward: bool = False
    ltx2_compact_av_cross_adaln: bool = False
    ltx2_compact_av_cross_adaln_min_tokens: Optional[int] = None
    ltx2_fp8_placement_scope: bool = False
    ltx2_attn_auto_dispatch: bool = False
    ltx2_flash_attn_4: bool = False
    ltx2_prompt_kv_checkpoint: bool = False
    ltx2_prompt_kv_checkpoint_max_mb: Optional[int] = None
    ltx2_padded_prompt_trim: bool = False
    ltx2_partial_gradient_checkpointing: bool = False
    ltx2_compile_inner_blocks: bool = False
    ltx2_bounded_activation_offload: bool = False
    ltx2_activation_offload_max_inflight: Optional[int] = None
    ltx2_activation_offload_keep_trailing: Optional[int] = None
    ltx2_activation_offload_min_mb: Optional[float] = None
    ltx2_block_swap_async_backward: bool = False
    ltx2_block_swap_trainable_ring: bool = False
    ltx2_validate_training_tensors: bool = False
    ltx2_xm_k: int = Field(default=1, ge=1, le=32)
    ltx2_model_parallel: bool = False
    ltx2_model_parallel_devices: str = ""
    ltx2_model_parallel_splits: str = ""
    ltx2_mp_profile_transfers: bool = False
    ltx2_mp_profile_log_every: int = 20
    ltx2_mp_activation_codec: LTX2BoundaryCodec = "none"
    ltx2_mp_grad_codec: LTX2BoundaryCodec = "none"
    ltx2_mp_int8_block_size: int = 256
    ltx2_remote_stage: bool = False
    ltx2_remote_stage_host: str = "127.0.0.1"
    ltx2_remote_stage_port: int = 7788
    ltx2_remote_stage_split: int = -1
    ltx2_remote_stage_specs: str = ""
    ltx2_remote_stage_timeout: float = 600.0
    ltx2_remote_stage_codec: LTX2RemoteActivationCodec = "none"
    ltx2_remote_stage_grad_codec: LTX2BoundaryCodec = "none"
    ltx2_remote_stage_int8_block_size: int = 256
    ltx2_remote_stage_metadata_cache: bool = True
    ltx2_remote_stage_metadata_cache_size: int = 8
    ltx2_remote_stage_aq_key_mode: LTX2RemoteAqKeyMode = "sample"
    ltx2_remote_stage_aq_stochastic: bool = True
    ltx2_remote_stage_aq_cache_size: int = 0
    ltx2_remote_stage_trainable: bool = False
    ltx2_remote_stage_trainable_scope: LTX2RemoteTrainableScope = "auto"
    ltx2_remote_stage_learning_rate: Optional[float] = None
    ltx2_remote_stage_weight_decay: float = 0.01
    ltx2_remote_stage_max_grad_norm: float = 0.0
    ltx2_remote_stage_checkpoint_dir: str = ""
    ltx2_remote_stage_prune_local_blocks: bool = False
    mixed_precision: str = "no"
    full_fp16: bool = False
    full_bf16: bool = False
    ffn_chunk_target: Optional[str] = None
    ffn_chunk_size: int = 0
    use_pinned_memory_for_block_swap: bool = False
    block_swap_h2d_only: bool = False
    block_swap_ring_size: int = 2
    block_swap_granularity: Literal["block", "layer"] = "block"
    img_in_txt_in_offloading: bool = False

    # Compile
    compile: bool = False
    compile_backend: str = "inductor"
    compile_mode: str = "default"
    inductor_config: str = ""
    compile_dynamic: bool | str | None = False
    compile_fullgraph: bool = False
    compile_cache_size_limit: Optional[int] = None
    compile_auto_cache_size_limit: bool = False
    compile_fallback_to_eager: bool = False
    compile_cudagraph_mark_step: bool = False
    dynamo_backend: str = "NO"
    dynamo_mode: Optional[Literal["default", "reduce-overhead", "max-autotune"]] = None
    dynamo_fullgraph: bool = False
    dynamo_dynamic: bool = False
    dynamo_use_regional_compilation: bool = False

    # CUDA
    cuda_allow_tf32: bool = False
    cuda_cudnn_benchmark: bool = False
    cuda_memory_fraction: Optional[float] = None
    disable_numpy_memmap: bool = False
    ddp_timeout: Optional[int] = None
    ddp_gradient_as_bucket_view: bool = False
    ddp_static_graph: bool = False
    ddp_find_unused_parameters: bool = False

    # Sampling
    sample_every_n_steps: Optional[int] = None
    sample_every_n_epochs: Optional[int] = None
    sample_prompts: str = ""
    sample_prompts_text: str = ""
    precache_sample_prompts: bool = False
    use_precached_sample_prompts: bool = False
    sample_prompts_cache: str = ""
    use_precached_sample_latents: bool = False
    sample_latents_cache: str = ""
    caption_field: str = ""
    sample_sampling_preset: SamplingPreset = "defaults"
    sample_sigma_schedule: SampleSigmaSchedule = "auto"
    sample_sampler: SampleSampler = "auto"
    sample_use_default_negative_prompt: Optional[bool] = None
    height: Optional[int] = None
    width: Optional[int] = None
    sample_num_frames: Optional[int] = None
    video_cfg_scale: Optional[float] = None
    audio_cfg_scale: Optional[float] = None
    video_modality_scale: Optional[float] = None
    audio_modality_scale: Optional[float] = None
    stg_scale: Optional[float] = None
    stg_blocks: str = ""
    stg_mode: Optional[Literal["video", "audio", "both"]] = None
    rescale_scale: Optional[float] = None
    video_rescale_scale: Optional[float] = None
    audio_rescale_scale: Optional[float] = None
    sample_with_offloading: bool = False
    sample_merge_audio: bool = False
    sample_disable_audio: bool = False
    sample_at_first: bool = False
    sample_tiled_vae: bool = False
    sample_vae_tile_size: Optional[int] = 512
    sample_vae_tile_overlap: Optional[int] = 64
    sample_vae_temporal_tile_size: Optional[int] = 0
    sample_vae_temporal_tile_overlap: Optional[int] = 8
    sample_two_stage: bool = False
    spatial_upsampler_path: str = ""
    temporal_upsampler_path: str = ""
    distilled_lora_path: str = ""
    sample_stage2_steps: int = 3
    sample_stage1_distilled_lora_multiplier: Optional[float] = None
    sample_stage2_distilled_lora_multiplier: Optional[float] = None
    sample_audio_only: bool = False
    sample_disable_flash_attn: bool = False
    sample_i2v_token_timestep_mask: bool = True
    sample_audio_subprocess: bool = True
    sample_include_reference: bool = False
    reference_downscale: int = 1
    reference_temporal_scale: int = 1
    reference_frames: int = 1

    # Validation
    validate_every_n_steps: Optional[int] = None
    validate_every_n_epochs: Optional[int] = None
    validation_dataset_config: str = ""
    validate_at_start: bool = False
    validation_seed: Optional[int] = None
    validation_timestep_bins: int = 4
    validation_min_timestep: int = 0
    validation_max_timestep: int = 1000
    max_validation_items: Optional[int] = None

    # Output
    output_dir: str = ""
    output_name: str = "minimax_h3_lora"
    save_every_n_epochs: Optional[int] = None
    save_every_n_steps: Optional[int] = None
    save_request_file: Optional[str] = None
    save_and_stop_request_file: Optional[str] = None
    save_last_n_checkpoints: Optional[int] = None
    async_checkpoint_save: bool = False
    save_state: bool = False
    save_state_mode: Literal["full", "minimal"] = "full"
    save_state_on_train_end: bool = False
    save_checkpoint_metadata: bool = False
    no_metadata: bool = False
    no_convert_to_comfy: bool = False
    log_with: Optional[str] = None
    logging_dir: str = ""
    log_prefix: str = ""
    log_tracker_name: str = ""
    log_tracker_config: str = ""
    log_config: bool = False
    wandb_run_name: str = ""
    wandb_api_key: str = Field(default="", exclude=True, repr=False)
    log_cuda_memory_every_n_steps: Optional[int] = None
    resume: str = ""
    autoresume: bool = False
    reset_optimizer: bool = False
    reset_optimizer_params: bool = False
    reset_dataloader: bool = False
    training_comment: str = ""
    loss_type: Literal["mse", "mae", "l1", "huber", "smooth_l1"] = "mse"
    huber_delta: float = 1.0

    # Metadata
    metadata_title: str = ""
    metadata_author: str = ""
    metadata_description: str = ""
    metadata_license: str = ""
    metadata_tags: str = ""
    metadata_reso: str = ""
    metadata_arch: str = ""

    # HuggingFace upload
    huggingface_repo_id: str = ""
    huggingface_repo_type: str = ""
    huggingface_path_in_repo: str = ""
    huggingface_token: str = Field(default="", exclude=True, repr=False)
    huggingface_repo_visibility: str = ""
    save_state_to_huggingface: bool = False
    resume_from_huggingface: bool = False
    async_upload: bool = False

    # Dataset
    dataset_manifest: str = ""

    # Preservation
    blank_preservation: bool = False
    blank_preservation_args: str = ""
    blank_preservation_multiplier: float = 1.0
    dop: bool = False
    dop_args: str = ""
    dop_class: str = ""
    dop_multiplier: float = 1.0
    dop_mode: Literal["fixed", "caption_replace"] = "fixed"
    dop_trigger: str = ""
    dop_replacements: str = ""
    dop_prompt_bank: str = ""
    dop_loss_type: Literal["mse", "relative_mse", "relative_huber"] = "mse"
    dop_huber_delta: float = 1.0
    dop_relative_eps: float = 1e-6
    dop_temporal_weight: float = 0.0
    dop_inside_weight: float = 1.0
    dop_outside_weight: float = 1.0
    dop_timestep_bins: int = 0
    dop_timestep_min: float = 0.0
    dop_timestep_max: float = 1.0
    dop_timestep_weight: Literal["none", "snr", "inverse_snr", "mid"] = "none"
    dop_adaptive_target: float = 0.0
    dop_adaptive_ema: float = 0.95
    dop_adaptive_rate: float = 0.1
    dop_adaptive_min: float = 0.0
    dop_adaptive_max: float = 100.0
    dop_adaptive_warmup: int = 0
    dop_microbatch: int = 0
    dop_anchor_size: int = 0
    dop_anchor_interval: int = 0
    dop_anchor_weight: float = 1.0
    dop_anchor_path: str = ""
    dop_strict_cache: bool = True
    prior_divergence: bool = False
    prior_divergence_args: str = ""
    prior_divergence_multiplier: float = 0.1
    use_precached_preservation: bool = False
    preservation_prompts_cache: str = ""

    # TARP / DCR (arXiv:2603.18600)
    tarp: bool = False
    tarp_args: str = ""
    tarp_window_multiplier: int = 3
    dcr: bool = False
    dcr_args: str = ""
    dcr_reference_detach: bool = True
    av_cross_grad_surgery: bool = False
    av_cross_grad_surgery_args: str = ""
    av_attention_loss_weighting: bool = False
    av_attention_loss_max: float = 1.5
    av_attention_loss_warmup_steps: int = 400

    # Audio Metrics
    audio_metrics: bool = False
    audio_metrics_args: str = ""
    audio_metrics_mel_metrics: bool = False
    audio_metrics_mel_compute_every: int = 100
    audio_metrics_clap_similarity: bool = False
    audio_metrics_clap_fad: bool = False
    audio_metrics_clap_fad_min_samples: int = 513
    audio_metrics_av_onset_alignment: bool = False
    audio_metrics_av_desync: bool = False
    audio_metrics_av_desync_checkpoint: str = ""
    audio_metrics_av_desync_device: Literal["cpu", "cuda", "auto"] = "cpu"
    audio_metrics_av_desync_max_length_s: float = 8.0

    # Differential Guidance
    differential_guidance: bool = False
    differential_guidance_scale: float = 3.0
    differential_guidance_schedule: Literal["constant", "linear", "cosine"] = "constant"
    differential_guidance_start_scale: float = 1.0
    differential_guidance_end_scale: float = 1.0
    differential_guidance_warmup_steps: int = 0
    differential_guidance_hold_steps: int = 0
    differential_guidance_decay_steps: int = 0
    differential_guidance_timestep_mode: Literal["none", "mid", "snr", "inverse_snr"] = "none"
    differential_guidance_timestep_floor: float = 1.0
    differential_guidance_normalize_residual: bool = False
    differential_guidance_residual_clip: float = 0.0
    differential_guidance_adaptive_target_norm: float = 0.0
    differential_guidance_adaptive_target_ratio: float = 0.0
    differential_guidance_adaptive_ema: float = 0.95
    differential_guidance_adaptive_rate: float = 0.1
    differential_guidance_adaptive_min: float = 0.25
    differential_guidance_adaptive_max: float = 4.0

    # CREPA
    crepa: bool = False
    crepa_args: str = ""
    crepa_mode: Literal["backbone", "dino"] = "backbone"
    crepa_student_block_idx: int = 16
    crepa_teacher_block_idx: int = 32
    h3_crepa_teacher_block_idx: int = 33
    crepa_dino_model: Literal["dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14"] = "dinov2_vitb14"
    crepa_lambda: float = 0.1
    crepa_tau: float = 1.0
    crepa_num_neighbors: int = 2
    crepa_schedule: Literal["constant", "linear", "cosine"] = "constant"
    crepa_warmup_steps: int = 0
    crepa_normalize: bool = True
    crepa_cutoff_step: int = 0
    crepa_similarity_threshold: Optional[float] = None
    crepa_similarity_ema_decay: float = 0.99
    crepa_threshold_mode: Literal["permanent", "recoverable"] = "permanent"

    # Self-Flow
    self_flow: bool = False
    self_flow_args: str = ""
    self_flow_teacher_mode: Literal["base", "ema", "partial_ema"] = "ema"
    self_flow_student_block_idx: int = 16
    self_flow_teacher_block_idx: int = 32
    self_flow_student_block_ratio: Optional[float] = None
    self_flow_teacher_block_ratio: Optional[float] = None
    self_flow_student_block_stochastic_range: int = 0
    self_flow_lambda: float = 0.1
    self_flow_lambda_audio: float = 0.0
    self_flow_mask_ratio: float = 0.1
    self_flow_frame_level_mask: bool = False
    self_flow_mask_focus_loss: bool = False
    self_flow_max_loss: float = 0.0
    self_flow_teacher_momentum: float = 0.999
    self_flow_dual_timestep: bool = True
    self_flow_projector_lr: Optional[float] = None
    self_flow_projector_activation: Literal["silu", "gelu"] = "silu"
    self_flow_temporal_mode: Literal["off", "frame", "delta", "hybrid"] = "off"
    self_flow_lambda_temporal: float = 0.0
    self_flow_lambda_delta: float = 0.0
    self_flow_temporal_tau: float = 1.0
    self_flow_num_neighbors: int = 2
    self_flow_temporal_granularity: Literal["frame", "patch"] = "frame"
    self_flow_patch_spatial_radius: int = 0
    self_flow_patch_match_mode: Literal["hard", "soft"] = "hard"
    self_flow_delta_num_steps: int = 1
    self_flow_motion_weighting: Literal["none", "teacher_delta"] = "none"
    self_flow_motion_weight_strength: float = 0.0
    self_flow_temporal_schedule: Literal["constant", "linear", "cosine", "polynomial"] = "constant"
    self_flow_temporal_warmup_steps: int = 0
    self_flow_temporal_max_steps: int = 0
    self_flow_schedule_end_weight: float = 0.0
    self_flow_schedule_power: float = 1.0
    self_flow_schedule_cutoff_step: int = 0
    self_flow_similarity_cutoff: Optional[float] = None
    self_flow_similarity_ema_decay: float = 0.99
    self_flow_similarity_cutoff_mode: Literal["permanent", "recoverable"] = "permanent"
    self_flow_offload_teacher_features: bool = False

    # HFATO (ViBe - High-Frequency Awareness Training Objective)
    hfato: bool = False
    hfato_args: str = ""
    hfato_scale_factor: float = 0.5
    hfato_interpolation: Literal["trilinear", "nearest", "bilinear", "bicubic"] = "trilinear"
    hfato_probability: float = 1.0

    # Latent temporal objectives
    latent_temporal_weighting: bool = False
    latent_temporal_weighting_args: str = ""
    latent_temporal_weighting_alpha: float = 0.5
    latent_temporal_weighting_mode: Literal["log", "linear"] = "log"
    latent_temporal_weighting_normalize: Literal["mean", "max", "none"] = "mean"
    latent_temporal_weighting_clip_min: float = 0.5
    latent_temporal_weighting_clip_max: float = 2.0
    latent_delta_loss: bool = False
    latent_delta_loss_args: str = ""
    latent_delta_loss_weight: float = 0.03
    latent_delta_loss_order: Literal["1", "2", "1+2", "both"] = "1"
    latent_delta_loss_target: Literal["x0", "velocity"] = "x0"
    latent_delta_loss_sigma_min: float = 0.05
    latent_delta_loss_sigma_max: float = 0.85
    latent_delta_loss_second_order_weight: float = 0.5
    latent_delta_loss_type: Literal["mse", "l1", "huber", "smooth_l1"] = "mse"
    latent_delta_loss_huber_delta: float = 1.0

    # Audio features
    av_curriculum_mode: Literal["none", "alternating", "two_stage"] = "none"
    av_curriculum_interval_steps: int = 1
    av_curriculum_start_modality: Literal["video", "audio"] = "video"
    av_curriculum_stage1_steps: int = 0
    av_curriculum_stage1_policy: Literal["video", "audio", "joint"] = "video"
    av_curriculum_stage2_policy: Literal["video", "audio", "joint"] = "joint"
    audio_loss_balance_mode: Literal["none", "inv_freq", "ema_mag", "uncertainty", "ogm_ge"] = "none"
    audio_loss_balance_beta: float = 0.01
    audio_loss_balance_eps: float = 0.05
    audio_loss_balance_min: float = 0.05
    audio_loss_balance_max: float = 4.0
    audio_loss_balance_ema_init: float = 1.0
    audio_loss_balance_target_ratio: float = 0.33
    audio_loss_balance_ema_decay: float = 0.99
    uncertainty_lr: Optional[float] = None
    ogm_ge_alpha: float = 0.3
    ogm_ge_noise_std: float = 0.0
    independent_audio_timestep: bool = False
    audio_silence_regularizer: bool = False
    audio_silence_regularizer_weight: float = 1.0
    audio_supervision_mode: Literal["off", "warn", "error"] = "off"
    audio_supervision_warmup_steps: int = 50
    audio_supervision_check_interval: int = 50
    audio_supervision_min_ratio: float = 0.9
    audio_dop: bool = False
    audio_dop_args: str = ""
    audio_dop_multiplier: float = 0.5
    audio_bucket_strategy: Optional[str] = None
    audio_bucket_interval: Optional[float] = None
    audio_only_sequence_resolution: int = 64
    min_audio_batches_per_accum: int = 0
    audio_batch_probability: Optional[float] = None
    cts_lambda_video_driven: float = 0.0
    cts_lambda_audio_driven: float = 0.0
    modality_freeze_check_interval: int = 0
    modality_freeze_ratio_threshold: float = 0.5
    modality_freeze_warmup_steps: int = 100
    modality_freeze_ema_decay: float = 0.99

    # Loss weighting
    video_loss_weight: float = 1.0
    audio_loss_weight: float = 1.0

    # Audio timing (also applies to caching when set on training side)
    preserve_audio_timing: bool = False

    # Misc
    separate_audio_buckets: bool = False
    max_data_loader_n_workers: Optional[int] = None
    persistent_data_loader_workers: bool = False
    dataloader_pin_memory: bool = False
    dataloader_prefetch_factor: Optional[int] = None
    # Composable conditioning recipe (TOML path). When set it is AUTHORITATIVE and mutually exclusive
    # with the individual conditioning controls below: the command builder emits only
    # --ltx2_conditioning_config and omits the flags the recipe owns (--lora_target_preset,
    # --ic_lora_strategy / --ic_lora_ref_probability, first_frame, spatial_crop, inpaint, extend,
    # audio variants, train_direction). --ltx2_mode, reference dirs, keyframe and video-anchor still
    # apply. Empty = use the individual controls.
    ltx2_conditioning_config: str = ""
    # Structured recipe built in the GUI Conditioning tab. When enabled (and non-empty) it is serialized
    # to a TOML recipe and used as --ltx2_conditioning_config (authoritative), taking priority over the
    # ltx2_conditioning_config path above. Disabled by default -> no command change.
    conditioning_recipe: ConditioningRecipe = Field(default_factory=ConditioningRecipe)
    ltx2_first_frame_conditioning_p: float = 0.1
    # Endpoint-keyframe training (orthogonal to --ic_lora_strategy)
    keyframe_endpoint_training: bool = False
    keyframe_first_frame_p: float = 1.0
    keyframe_last_frame_p: float = 1.0
    keyframe_random_interior_p: float = 0.0
    keyframe_max_random_interior: int = 0
    ltx2_graded_conditioning: bool = False
    ltx2_causal_temporal_attention: bool = False
    ltx2_soft_av_alignment: bool = False
    ltx2_soft_av_alignment_sigma: float = 1.0
    video_anchor_training: bool = False
    video_anchor_probability: float = 0.5
    video_anchor_count: int = 1
    video_anchor_strategy: Literal["endpoints", "random", "endpoints_random"] = "endpoints_random"
    video_anchor_strength: float = 1.0
    # Spatial-crop region conditioning (outpaint via a clean rectangular region).
    # The region itself is set per dataset (spatial_crop_region in the dataset config);
    # only the master flag / probability / invert are CLI args.
    ltx2_spatial_crop: bool = False
    ltx2_spatial_crop_probability: float = 0.0
    ltx2_spatial_crop_invert: bool = False
    # Inpaint/outpaint mask conditioning. Reuses the dataset's loss_mask_directory mask: while on,
    # the mask is binarized and used as a clean conditioning region (not a loss weight). Only the
    # master flag / probability / invert / threshold are CLI args.
    ltx2_inpaint_mask: bool = False
    ltx2_inpaint_mask_probability: float = 0.0
    ltx2_inpaint_mask_invert: bool = False
    ltx2_inpaint_mask_threshold: float = 0.5
    # Audio inpaint conditioning (audio analog; mask from the dataset's audio_cond_mask_directory).
    ltx2_audio_inpaint_mask: bool = False
    ltx2_audio_inpaint_mask_probability: float = 0.0
    ltx2_audio_inpaint_mask_invert: bool = False
    ltx2_audio_inpaint_mask_threshold: float = 0.5
    # Video extension conditioning. Enabled when prefix or suffix frames > 0; the first/last N
    # latent frames are kept clean (auto-derived from the target). The frame counts are the opt-in.
    ltx2_extend_prefix_frames: int = 0
    ltx2_extend_suffix_frames: int = 0
    ltx2_extend_probability: float = 1.0
    # Optional independent per-side probabilities. When either is set the prefix and suffix are drawn
    # independently (a sample can get prefix-only / suffix-only / both / neither); the unset side falls
    # back to the shared probability. Leave blank (None) for a single shared draw.
    ltx2_extend_prefix_p: Optional[float] = None
    ltx2_extend_suffix_p: Optional[float] = None
    # Audio extension conditioning (audio analog of the video extension above; requires an
    # audio-bearing mode). First/last N audio latent timesteps kept clean (auto-derived).
    ltx2_audio_extend_prefix_frames: int = 0
    ltx2_audio_extend_suffix_frames: int = 0
    ltx2_audio_extend_probability: float = 1.0
    ltx2_audio_extend_prefix_p: Optional[float] = None
    ltx2_audio_extend_suffix_p: Optional[float] = None
    # Directional training mode (requires --ltx2_mode av). "joint" = normal joint AV (default);
    # "a2v" freezes audio and generates video; "v2a" freezes video and generates audio (foley).
    ltx2_train_direction: str = "joint"

    # Advanced output, diagnostics, and EMA. These are common CLI flags and are
    # persisted here so both LoRA and full-finetune dashboard flows can expose them.
    save_precision: Optional[Literal["float", "fp32", "fp16", "bf16"]] = None
    log_grad_metrics: bool = False
    use_ema: bool = False
    ema_decay: float = 0.9999
    ema_update_after_step: int = 100
    ema_update_every: int = 1
    save_ema_only: bool = False
    ema_cpu_offload: bool = False
    accelerate_extra_args: str = ""
    extra_args: str = ""


class FullFinetuneConfig(TrainingConfig):
    model_config = ConfigDict(extra="ignore")
    # Older projects may contain model_type=minimax_h3 although this route was LTX-only.
    backend: Literal["ltx2", "minimax_h3"] = "ltx2"

    # Defaults target typical training runs.
    learning_rate: float = 1e-6
    optimizer_type: str = "Adafactor"
    lr_scheduler: str = "constant_with_warmup"
    lr_warmup_steps: int = 500
    max_train_steps: int = 50000
    gradient_checkpointing: bool = True
    full_bf16: bool = True
    flash_attn: bool = True
    fused_backward_pass: bool = True
    mem_eff_save: bool = True
    output_name: str = "ltx2_full_ft"
    save_every_n_steps: Optional[int] = 1000
    network_module: Optional[str] = None

    # Gradient noise-scale probe (diagnostic; skips training when noise_scale_probe > 0).
    noise_scale_probe: int = 0
    noise_scale_probe_rounds: int = 5
    noise_scale_probe_param_frac: float = 1.0

    # Full fine-tune optimizer/saving options.
    base_optimizer_args: str = ""
    no_final_save: bool = False
    save_comfy_format: bool = False
    save_merged_checkpoint: bool = False

    # FP8 GEMM full-FT (sm_89+, mutually exclusive with LoRA / qgalore_full_ft / fp8_scaled).
    fp8_gemm: bool = False
    fp8_gemm_targets: str = "video"
    fp8_gemm_grad_dtype: Literal["e4m3", "e5m2"] = "e4m3"
    fp8_gemm_min_numel: int = 16384
    fp8_gemm_compile: bool = True
    fp8_gemm_scaling: Literal["tensor", "rowwise"] = "tensor"

    # int8 weight-only FFT (requires fused_backward_pass + factored optimizer).
    int8_weights: bool = False
    int8_weights_targets: str = "video"
    int8_weights_min_numel: int = 16384
    int8_weights_group_size: int = 0
    int8_weights_outlier_quantile: float = 1.0
    int8_weights_sparse_ratio: float = 0.0
    int8_weights_convrot: str = ""
    int8_weights_w8a8: bool = False
    int8_weights_prequant: str = ""

    # Q-GaLore full fine-tune.
    qgalore_full_ft: bool = False
    qgalore_targets: str = "all"
    qgalore_rank: int = 256
    qgalore_update_proj_gap: int = 200
    qgalore_scale: float = 0.25
    qgalore_proj_type: str = "std"
    qgalore_proj_quant: bool = True
    qgalore_proj_bits: int = 4
    qgalore_proj_group_size: int = 256
    qgalore_weight_bits: int = 8
    qgalore_weight_group_size: int = 0
    qgalore_stochastic_round: bool = True
    qgalore_min_weight_numel: int = 16384
    qgalore_max_modules: Optional[int] = None
    qgalore_load_device: Literal["cuda", "cpu"] = "cuda"
    qgalore_cos_threshold: float = 0.4
    qgalore_gamma_proj: float = 2.0
    qgalore_queue_size: int = 5
    qgalore_svd_method: Literal["full", "lowrank"] = "lowrank"
    qgalore_svd_oversampling: int = 32
    qgalore_svd_niter: int = 1
    qgalore_dequantize_save: bool = True
    qgalore_streaming_dequantize_save: bool = False
    qgalore_streaming_dequantize_device: Literal["cpu", "cuda"] = "cpu"

    # APOLLO full fine-tune.
    apollo_rank: int = 256
    apollo_update_proj_gap: int = 200
    apollo_scale: float = 1.0
    apollo_proj: Literal["random", "svd"] = "random"
    apollo_proj_type: Literal["std", "reverse_std", "left", "right"] = "std"
    apollo_scale_type: Literal["channel", "tensor"] = "channel"
    apollo_update_rule: Literal["apollo", "fira"] = "apollo"
    qapollo_optim_bits: Literal[8, 32] = 8

    # Full fine-tune-only controls.
    ltx2_finetune_block_swap_mode: Literal["default", "linear", "full"] = "default"
    ltx2_finetune_block_swap_mask: str = "all"
    freeze_early_blocks: int = 0
    freeze_block_indices: str = ""
    block_lr_scales: str = ""
    non_block_lr_scale: float = 1.0
    attn_geometry_lr_scale: float = 1.0
    freeze_attn_geometry: bool = False
    freeze_audio_params: bool = False
    audio_param_lr_scale: float = 1.0

    # Validation (EMA fields are inherited from TrainingConfig).
    validation_dataset_config: str = ""
    validation_extra_configs: str = ""
    num_validation_batches: Optional[int] = None
    validation_timesteps: str = ""

    # Instrumentation.
    log_weight_drift_every: int = 0
    weight_drift_target: Literal["attn_norm_bias", "attn_geometry", "all_trainable"] = "all_trainable"
    weight_drift_top_k: int = 20
    log_grad_norm_every: int = 0
    grad_norm_target: Literal["attn_norm_bias", "attn_geometry", "all_trainable"] = "all_trainable"
    grad_norm_top_k: int = 20
    log_output_drift_every: int = 0
    output_drift_batches: int = 1
    output_drift_timestep: float = 500.0


class H3FullFinetuneConfig(BaseModel):
    """Independent dense H3 settings; defaults match the H3 FFT parser."""

    model_type: Literal["minimax_h3"] = "minimax_h3"
    h3_model: str = ""
    h3_training_mode: Literal["fl2va", "ref2va", "ref2va_omni"] = "fl2va"
    h3_loss_balance: Literal["token", "modality"] = "token"
    h3_advanced_options: str = ""
    h3_linear_cache_blocks: int = Field(default=0, ge=0, le=50)
    h3_linear_cache_dtype: Literal["bf16", "fp8"] = "bf16"
    h3_linear_cache_mode: Literal["out_fc2", "fc1", "ffn_out", "all"] = "ffn_out"
    h3_linear_cache_max_ram_gib: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    h3_bf16_tma_dw: bool = False
    h3_freeze_blocks: str = ""
    h3_freeze_params: str = Field(default="", description="One regex per line. Blank lines are ignored.")

    def freeze_patterns(self) -> list[str]:
        return [line for line in self.h3_freeze_params.splitlines() if line.strip()]

    h3_one_frame: bool = False
    dataset_config: str = ""
    learning_rate: float = 1e-6
    optimizer_args: str = "scale_parameter=False relative_step=False warmup_init=False"
    lr_scheduler: Literal["constant", "constant_with_warmup", "linear", "cosine", "cosine_with_restarts", "polynomial"] = (
        "constant_with_warmup"
    )
    lr_warmup_steps: int = 0
    max_train_steps: int = 1600
    gradient_accumulation_steps: int = 1
    h3_timestep_sampling: Optional[Literal["uniform", "sigmoid", "shift", "logsnr", "sigma"]] = None
    full_bf16: bool = True
    adafactor_triton: bool = False
    h3_apollo_mini: bool = False
    h3_attention_mxfp8: Literal["off", "forward", "forward_dx", "forward_dx_tma_qkv_dw", "forward_dx_dw"] = "off"
    h3_attention_kernel: Literal["default", "sm120_fp8", "sm120_fp8_hadamard"] = "default"
    h3_quartet2_attention: bool = False
    h3_quartet2_ffn: bool = False
    h3_quartet2_backward: Literal["nvfp4"] = "nvfp4"
    h3_quartet2_bf16_tail: int = 0
    h3_quartet2_mxfp8_tail: int = 0
    h3_checkpoint_keep: Literal["none", "attention", "qkv", "adaln", "mlp"] = "none"
    blocks_to_swap: int = 0
    use_pinned_memory_for_block_swap: bool = False
    block_swap_ring_size: int = 2
    block_swap_trainable_ring: bool = False
    h3_split_trainable_ring: bool = False
    h3_defer_ring_writeback: bool = False
    block_swap_pin_pool_blocks: int = 1
    h3_short_batch_swap: int = 0
    h3_short_batch_max_latent_frames: int = 0
    h3_multi_timestep_per_clip: bool = False
    h3_sequential_draws: int = Field(default=0, ge=0)
    h3_pack_clips: bool = False
    h3_pack_tokens: int = Field(default=0, ge=0)
    h3_block_stationary_batch: bool = False
    h3_async_sample_vae_device: str = ""
    h3_sample_vae_queue_dir: str = ""
    h3_immiscible: bool = False
    mem_eff_save: bool = True
    skip_final_save: bool = False
    output_dir: str = ""
    output_name: str = "minimax_h3_full_finetune"
    save_every_n_steps: Optional[int] = None
    save_state: bool = False
    resume: str = ""
    resume_from_huggingface: bool = False
    autoresume: bool = False
    sample_prompts: str = ""
    sample_every_n_steps: Optional[int] = None
    validation_dataset_config: str = ""
    validate_at_start: bool = False
    validate_every_n_steps: Optional[int] = None


class InferenceConfig(BaseModel):
    model_type: Literal["ltx2", "minimax_h3"] = "minimax_h3"
    ltx2_checkpoint: str = ""
    h3_model: str = ""
    h3_text_encoder: str = ""
    h3_tokenizer: str = ""
    h3_video_vae: str = ""
    h3_audio_vae: str = ""
    h3_text_encoder_quantization: Literal["none", "int8", "nf4", "nvfp4", "nvfp4_awq"] = "none"
    h3_text_encoder_blocks_to_stream: int = 0
    # None preserves the legacy interpretation of none/0 as inherited values.
    h3_text_encoder_quantization_inherit: Optional[bool] = None
    h3_text_encoder_blocks_to_stream_inherit: Optional[bool] = None
    h3_nvfp4_scaled_mm: bool = False
    h3_text_visual_max_pixels: int | None = Field(default=None, ge=0)
    h3_text_visual_max_tokens: int | None = Field(default=None, ge=0)
    h3_image_mode: Literal["none", "first", "first_last"] = "none"
    h3_image_frame_count: int = 5
    h3_one_frame: bool = False
    h3_condition_images: str = ""
    h3_one_frame_options: str = ""
    h3_select_frame: int = 0
    h3_frame_count: Optional[int] = None
    h3_duration: int = 5
    h3_ratio: Literal["adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"] = "16:9"
    h3_first_frame: str = ""
    h3_last_frame: str = ""
    h3_reference_image: str = ""
    h3_reference_video: str = ""
    h3_reference_audio: str = ""
    h3_keyframes: str = ""
    h3_reference_image_short_edge: int = 2048
    h3_reference_image_size_mode: Literal["short_edge", "target_area"] = "short_edge"
    h3_reference_image_max_pixels: int = 0
    h3_reference_video_short_edge: int = 768
    h3_reference_video_max_pixels: int = 1032192
    h3_reference_video_fps: float = 0.0
    h3_reference_video_stride_rope: bool = False
    h3_guide_images: str = ""
    h3_guide_videos: str = ""
    h3_guide_audios: str = ""
    h3_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    h3_int8_convrot_base: bool = False
    h3_blocks_to_swap: int = 0
    h3_block_swap_h2d_only: bool = False
    h3_block_swap_ring_size: int = 2
    h3_block_swap_granularity: Literal["block", "layer"] = "block"
    h3_use_pinned_memory_for_block_swap: bool = False
    h3_compile: bool = False
    h3_compile_backend: str = "inductor"
    h3_compile_mode: Literal["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"] = (
        "max-autotune-no-cudagraphs"
    )
    h3_compile_dynamic: Optional[Literal["true", "false", "auto"]] = None
    h3_compile_fullgraph: bool = False
    h3_compile_cache_size_limit: Optional[int] = None
    h3_compile_auto_cache_size_limit: bool = False
    h3_compile_fallback_to_eager: bool = False
    h3_inductor_config: str = ""
    h3_fused_qk_norm_rope: bool = False
    h3_sampler: Optional[Literal["euler", "sde", "res_2s", "res_2m"]] = None
    h3_base_schedule: Optional[Literal["linear", "beta", "beta57"]] = None
    h3_sde_eta: Optional[float] = None
    h3_video_shift: Optional[float] = None
    h3_audio_shift: Optional[float] = None
    h3_res_c2: Optional[float] = None
    h3_target_noise_coupling: Optional[Literal["independent", "shared"]] = None
    h3_reference_route: Optional[Literal["dual", "qwen_image_only", "dit_latent_only", "text_only"]] = None
    h3_ref_visual_token_compress_mode: Literal["merge", "drop"] = "merge"
    h3_ref_visual_token_keep_ratio: float = Field(default=1.0, strict=True, gt=0, le=1)
    h3_ref_qwen_visual_keep_ratio: Optional[float] = Field(default=None, strict=True, gt=0, le=1)
    h3_ref_vae_visual_keep_ratio: Optional[float] = Field(default=None, strict=True, gt=0, le=1)
    h3_learned_contexts: str = ""
    h3_learned_context_composition: Optional[Literal["prepend", "replace"]] = None
    h3_learned_context_multipliers: str = ""
    h3_null_guidance_scale: float = 0.0
    h3_inspect: bool = False
    vae: str = ""
    vae_dtype: Optional[Literal["bfloat16", "float16", "float32"]] = None
    device: Optional[str] = None
    gemma_root: str = ""
    gemma_safetensors: str = ""
    lora_weight: str = ""
    lora_multiplier: float | list[float] = 1.0
    h3_latent_upscaler: str = ""
    h3_latent_upscale_scale: float = 1.0
    h3_first_pass_scale: float = 0.0
    h3_first_pass_steps: int = 0
    h3_second_pass_strength: float = 0.5
    h3_first_pass_lora: bool = False
    include_patterns: str = ""
    exclude_patterns: str = ""
    prompt: str = ""
    negative_prompt: str = ""
    from_file: str = ""
    output_dir: str = "output"
    output_name: str = "minimax_h3_sample"
    sampling_preset: SamplingPreset = "defaults"
    sample_sigma_schedule: SampleSigmaSchedule = "auto"
    sample_sampler: SampleSampler = "auto"
    use_default_negative_prompt: Optional[bool] = None
    height: Optional[int] = None
    width: Optional[int] = None
    frame_count: Optional[int] = None
    frame_rate: Optional[float] = None
    sample_steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    cfg_scale: Optional[float] = None
    discrete_flow_shift: float = 5.0
    seed: Optional[int] = None
    video_cfg_scale: Optional[float] = None
    audio_cfg_scale: Optional[float] = None
    video_modality_scale: Optional[float] = None
    audio_modality_scale: Optional[float] = None
    video_rescale_scale: Optional[float] = None
    audio_rescale_scale: Optional[float] = None
    stg_scale: Optional[float] = None
    stg_blocks: str = ""
    stg_mode: Optional[Literal["video", "audio", "both"]] = None
    rescale_scale: Optional[float] = None
    av_bimodal_cfg: Optional[bool] = None
    av_bimodal_scale: Optional[float] = None
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16"
    ltx2_mode: Literal["video", "av", "audio"] = "video"
    attn_mode: str = "torch"
    flash_attn: bool = False
    flash3: bool = False
    sdpa: bool = False
    cudnn_attn: bool = False
    xformers: bool = False
    fp8_base: bool = False
    fp8_scaled: bool = False
    fp8_keep_blocks: str = ""
    fp8_w8a8: bool = False
    w8a8_mode: Literal["int8", "fp8"] = "int8"
    w8a8_backend: Optional[Literal["torch", "triton", "cutlass"]] = None
    fp8_upcast: bool = False
    fp8_upcast_stochastic: bool = False
    fp8_upcast_seed: int = 0
    nf4_base: bool = False
    nf4_block_size: int = 64
    loftq_init: bool = False
    loftq_iters: int = 2
    awq_calibration: bool = False
    awq_alpha: float = 0.25
    awq_num_batches: int = 8
    network_dim: int = 0
    split_attn_target: str = ""
    split_attn_mode: str = ""
    split_attn_chunk_size: int = 0
    ffn_chunk_target: str = ""
    ffn_chunk_size: int = 0
    offloading: bool = False
    blocks_to_swap: Optional[int] = None
    use_pinned_memory_for_block_swap: bool = False
    gemma_load_in_8bit: bool = False
    gemma_load_in_4bit: bool = False
    gemma_bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    gemma_bnb_4bit_disable_double_quant: bool = False
    gemma_fp8_weight_offload: bool = True
    sample_i2v_token_timestep_mask: bool = True
    reference_downscale: int = 1
    reference_temporal_scale: int = 1
    reference_frames: int = 1
    sample_include_reference: bool = False
    reference_image: str = ""
    reference_video: str = ""
    reference_audio: str = ""
    ic_lora_strategy: Literal["auto", "none", "v2v", "av_ic", "video_ref_only_av", "audio_ref_ic"] = "auto"
    av_cross_attention_mode: Literal["both", "a2v_only", "v2a_only", "none"] = "both"
    inpaint_mask: str = ""
    inpaint_source: str = ""
    inpaint_invert: Optional[bool] = None
    inpaint_threshold: Optional[float] = None
    extend_prefix: str = ""
    extend_prefix_frames: Optional[int] = None
    outpaint_region: str = ""
    outpaint_source: str = ""
    drive_video: str = ""
    drive_audio: str = ""
    audio_prefix: str = ""
    audio_prefix_seconds: Optional[float] = None
    audio_inpaint_audio: str = ""
    audio_inpaint_interval: str = ""
    sample_disable_audio: bool = False
    sample_audio_only: bool = False
    sample_merge_audio: bool = False
    sample_audio_subprocess: bool = True
    sample_two_stage: bool = False
    spatial_upsampler_path: str = ""
    temporal_upsampler_path: str = ""
    distilled_lora_path: str = ""
    sample_stage2_steps: int = 3
    sample_stage1_distilled_lora_multiplier: Optional[float] = None
    sample_stage2_distilled_lora_multiplier: Optional[float] = None
    sample_tiled_vae: bool = False
    sample_vae_tile_size: int = 512
    sample_vae_tile_overlap: int = 64
    sample_vae_temporal_tile_size: int = 0
    sample_vae_temporal_tile_overlap: int = 8
    sample_disable_flash_attn: bool = False
    use_precached_sample_prompts: bool = False
    sample_prompts_cache: str = ""
    use_precached_sample_latents: bool = False
    sample_latents_cache: str = ""
    extra_args: str = ""

    def effective_h3_text_encoder_settings(self, caching: CachingConfig) -> tuple[str, int, bool]:
        quant_inherit = self.h3_text_encoder_quantization_inherit
        if quant_inherit is None:
            quant_inherit = self.h3_text_encoder_quantization == "none"
        stream_inherit = self.h3_text_encoder_blocks_to_stream_inherit
        if stream_inherit is None:
            stream_inherit = self.h3_text_encoder_blocks_to_stream == 0
        quant = caching.h3_text_encoder_quantization if quant_inherit else self.h3_text_encoder_quantization
        blocks = caching.h3_text_encoder_blocks_to_stream if stream_inherit else self.h3_text_encoder_blocks_to_stream
        scaled_mm = self.h3_nvfp4_scaled_mm or (
            caching.h3_nvfp4_scaled_mm
            and (self.h3_text_encoder_quantization_inherit is None or quant_inherit or quant == "nvfp4_awq")
        )
        return quant, blocks, scaled_mm


class RemoteStageServerConfig(BaseModel):
    ltx2_checkpoint: str = ""
    bind: str = "0.0.0.0"
    port: int = 7788
    device: str = "cuda:0"
    load_device: Optional[str] = None
    dtype: Literal["bfloat16", "float16", "float32", "bf16", "fp16", "fp32"] = "bfloat16"
    split: int = 0
    end: int = -1
    trainable: bool = False
    trainable_scope: LTX2RemoteTrainableScope = "auto"
    learning_rate: Optional[float] = None
    weight_decay: float = 0.01
    max_grad_norm: float = 0.0
    prune_non_stage_blocks: bool = False
    stage_only_device_placement: bool = True
    full_model_device_placement: bool = False
    block_only_load: bool = True
    network_module: Optional[str] = None
    network_dim: Optional[int] = None
    network_alpha: Optional[float] = None
    network_dropout: Optional[float] = None
    network_args: str = ""
    network_weights: str = ""
    network_lr: Optional[float] = None
    ltx2_mode: Literal["video", "av", "audio"] = "video"
    ltx2_audio_only_model: bool = False
    attn_mode: Literal["torch", "sdpa", "flash", "flash3", "xformers"] = "sdpa"
    fp8_scaled: bool = False
    fp8_w8a8: bool = False
    w8a8_mode: Literal["int8", "fp8"] = "int8"
    w8a8_backend: Optional[Literal["torch", "triton", "cutlass"]] = None
    fp8_upcast: bool = False
    fp8_upcast_stochastic: bool = False
    fp8_upcast_seed: int = 0
    fp8_keep_blocks: str = ""
    nf4_base: bool = False
    nf4_block_size: int = 32
    split_attn_target: Optional[str] = None
    split_attn_mode: Optional[str] = None
    split_attn_chunk_size: int = 0
    ffn_chunk_target: Optional[str] = None
    ffn_chunk_size: int = 0
    quantize_device: Optional[str] = None
    int8_block_size: int = 256
    log_level: str = "INFO"
    extra_args: str = ""


class RemoteStageLauncherConfig(BaseModel):
    ssh_user: str = ""
    ssh_port: int = 22
    ssh_extra_args: str = ""
    remote_root: str = ""
    remote_python: str = "python"
    ready_timeout: float = 120.0
    ready_poll_interval: float = 2.0
    log_level: str = "INFO"


class SliderTargetConfig(BaseModel):
    positive: str = ""
    negative: str = ""
    target_class: str = ""
    weight: float = 1.0


class SliderAnchorConfig(BaseModel):
    prompt: str = ""


class SliderConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")  # old projects may have fields that moved to TrainingConfig

    # Mode
    mode: Literal["text", "reference", "ic_reference", "ref2va"] = "text"
    reference_modality: Literal["video", "audio"] = "video"
    target_modality: Literal["video", "audio", "av"] = "video"
    pos_cache_dir: str = ""
    neg_cache_dir: str = ""
    text_cache_dir: str = ""
    reference_cache_dir: str = ""

    # Targets (text-only mode)
    targets: list[SliderTargetConfig] = Field(default_factory=lambda: [SliderTargetConfig()])

    # Anchors (text-only mode preservation)
    anchors: list[SliderAnchorConfig] = Field(default_factory=list)

    # Text mode settings
    guidance_strength: float = 1.0
    h3_guidance_strength: float = 1.0
    anchor_strength: float = 1.0
    anchor_cap_mult: float = 5.0
    batch_all_targets: bool = False
    latent_frames: int = 1
    latent_height: int = 512
    latent_width: int = 768
    h3_audio_latent_frames: int = 81

    # Sampling
    sample_slider_range: str = "-2,-1,0,1,2"

    # Slider-specific overrides (empty = inherit from training config)
    max_train_steps: int = 500
    output_name: str = "h3_slider"
    accelerate_extra_args: str = ""
    extra_args: str = ""


class RLConfig(BaseModel):
    """NFT/GRPO RL post-training (Phase A rollout cache + Phase B NFT loop).

    Shared model/LoRA/optimizer/memory settings are inherited from ``TrainingConfig``;
    only RL-specific values live here. Mirrors the flags registered by
    ``musubi_tuner.ltx2_rl_args`` (which themselves mirror the two RL drivers).
    """

    model_config = ConfigDict(extra="ignore")  # old projects may have moved fields

    # Two-phase workflow toggle
    phase: Literal["cache_rollouts", "train_rl"] = "cache_rollouts"
    online: bool = False  # Phase B: generate rollouts inline instead of replaying a cache

    # Rollout cache + prompts (Phase A writes, Phase B reads; online reads prompts directly)
    rl_rollout_cache: str = ""
    rl_prompts: str = ""
    rl_save_old_lora: str = ""  # Phase A: save the `old` fp32 snapshot for the Phase B invariant
    rl_dump_cache: str = ""  # online: also dump the inline rollouts (equivalence harness)

    # Reward zoo
    reward_fn: str = "iqa_quality:1.0,anti_noise:0.1"
    reward_args: str = ""  # key=value entries passed to each reward's setup()
    reward_plugins: str = ""  # whitespace-separated custom-reward .py paths (--reward_plugins)

    # Update rule (Phase B) + its hyperparameters
    rl_loss: Literal["nft", "rwr", "dpo", "ppo", "refl"] = "nft"
    rwr_temperature: float = 1.0
    dpo_beta: float = 5.0
    ppo_clip_eps: float = 0.2
    # ppo is trajectory-faithful DDPO: selecting it makes Phase A sample with the SDE sampler so the
    # per-step trajectory is cached; rl_sde_eta is the per-step noise level (shared by both phases).
    rl_sde_eta: float = 1.0
    # refl (differentiable-reward backprop): backprops a differentiable reward through the sampler
    # instead of a policy-gradient step. Online-only (generates rollouts inline, no cache), requires a
    # reward with kind="differentiable". nft_kl_beta weights its reference-x0 MSE term.
    refl_grad_steps: int = 1  # only the single final denoising step is implemented
    refl_renoise_samples: int = 1  # independent re-noise estimates averaged at that step
    refl_reward_weight: float = 1.0  # scale on the maximized reward term
    refl_av: bool = False

    # NFT loss coefficients. nft_kl_beta is a historical field name: it weights the shared
    # reference-prediction MSE for nft/rwr/ppo/refl, not a KL divergence.
    nft_beta_mix: float = 1.0
    nft_kl_beta: float = 1e-4
    nft_adv_clip_max: float = 5.0

    # GRPO / loop schedule
    rl_group_size: int = 8  # K samples per prompt (== GRPO group size)
    rl_timesteps_per_sample: int = 1
    rl_max_steps: int = 0  # 0 = ~one pass over the cache
    rl_decay_type: int = 1
    rl_log_vram: bool = False

    # Sample dimensions (rollout generation)
    sample_width: int = 768
    sample_height: int = 512
    sample_frames: int = 49
    sample_cfg: float = 1.0
    sample_steps: int = 20

    # RL-specific overrides (output name; everything else inherits from training config)
    output_name: str = "ltx2_rl_lora"
    accelerate_extra_args: str = ""
    extra_args: str = ""


class ProjectConfig(BaseModel):
    version: int = 5
    name: str = "New Project"
    project_dir: str = ""
    model_dir: str = ""  # directory where downloaded models are stored
    default_ltx2_checkpoint: str = ""
    default_gemma_root: str = ""
    default_gemma_safetensors: str = ""
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    caching: CachingConfig = Field(default_factory=CachingConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    full_finetune: FullFinetuneConfig = Field(default_factory=FullFinetuneConfig)
    h3_full_finetune: H3FullFinetuneConfig = Field(default_factory=H3FullFinetuneConfig)
    remote_stage_launcher: RemoteStageLauncherConfig = Field(default_factory=RemoteStageLauncherConfig)
    remote_stage_server: RemoteStageServerConfig = Field(default_factory=RemoteStageServerConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    slider: SliderConfig = Field(default_factory=SliderConfig)
    rl: RLConfig = Field(default_factory=RLConfig)

    @model_validator(mode="before")
    @classmethod
    def _migrate_project_config(cls, data):
        """Migrate project configuration fields from earlier schema versions."""
        if isinstance(data, dict) and "sampling" in data and "inference" not in data:
            data["inference"] = data.pop("sampling")
        if isinstance(data, dict):
            source_version = int(data.get("version") or 1)
            if source_version < 5 and isinstance(data.get("dataset"), dict):
                dataset_config = dict(data["dataset"])
                for collection in ("datasets", "validation_datasets"):
                    rows = dataset_config.get(collection)
                    if not isinstance(rows, list):
                        continue
                    migrated_rows = []
                    for row_index, raw_row in enumerate(rows):
                        if not isinstance(raw_row, dict):
                            migrated_rows.append(raw_row)
                            continue
                        row = dict(raw_row)
                        legacy_video = ""
                        legacy_audio = ""
                        if source_version < 4:
                            legacy_target_mode = row.pop("h3_target_mode", None)
                            if legacy_target_mode and not row.get("h3_target_modalities"):
                                row["h3_target_modalities"] = legacy_target_mode
                            legacy_video = row.pop("control_video_directory", "")
                            legacy_audio = row.pop("control_audio_directory", "")
                            if legacy_video and not row.get("source_video_directory"):
                                row["source_video_directory"] = legacy_video
                            if legacy_audio and not row.get("source_audio_directory"):
                                row["source_audio_directory"] = legacy_audio
                            if legacy_video and legacy_audio:
                                row["source_video_audio_paired"] = True

                        fixed_modality = str(row.get("control_modality") or "").lower()
                        ordered_modalities = str(row.get("control_modalities") or "").strip()
                        if ordered_modalities:
                            roles = [role.strip().lower() for role in ordered_modalities.replace(",", ";").split(";")]
                            if any(role not in {"av", "video", "audio"} for role in roles):
                                raise ValueError(
                                    f"{collection}[{row_index}].control_modalities must contain only av, video, or audio "
                                    "roles without empty entries"
                                )
                            ordered_modalities = ";".join(roles)
                            existing_roles = str(row.get("source_reference_modalities") or "").strip()
                            existing_roles = ";".join(role.strip().lower() for role in existing_roles.replace(",", ";").split(";"))
                            if row.get("source_reference_modality") or (existing_roles and existing_roles != ordered_modalities):
                                raise ValueError(
                                    f"{collection}[{row_index}].control_modalities conflicts with existing source reference roles"
                                )
                            row["source_reference_modalities"] = ordered_modalities
                            if fixed_modality:
                                logger.warning(
                                    "%s[%s]: migrating control_modalities to source_reference_modalities; "
                                    "the explicit ordered roles take precedence over control_modality=%s.",
                                    collection,
                                    row_index,
                                    fixed_modality,
                                )
                        elif fixed_modality:
                            if source_version < 4 and legacy_video and not legacy_audio:
                                row["source_video_audio_mode"] = fixed_modality
                            elif not (source_version < 4 and legacy_audio and not legacy_video and fixed_modality == "audio"):
                                if row.get("source_reference_modalities") or (
                                    row.get("source_reference_modality") and row["source_reference_modality"] != fixed_modality
                                ):
                                    raise ValueError(
                                        f"{collection}[{row_index}].control_modality conflicts with existing source reference roles"
                                    )
                                row["source_reference_modality"] = fixed_modality
                        row["control_modality"] = ""
                        row["control_modalities"] = ""
                        migrated_rows.append(row)
                    dataset_config[collection] = migrated_rows
                data["dataset"] = dataset_config
            training = data.get("training")
            if training is None:
                data["training"] = {
                    "output_dir": get_ltx2_training_output_dir_default(),
                    "network_module": get_ltx2_training_network_module_default(),
                }
            elif isinstance(training, dict):
                training = dict(training)
                if not training.get("output_dir"):
                    training["output_dir"] = get_ltx2_training_output_dir_default()
                if not training.get("network_module"):
                    training["network_module"] = get_ltx2_training_network_module_default()
                # Only model-retention fields can migrate safely. A legacy state-only
                # value must not start deleting model checkpoints after an upgrade.
                for legacy in ("save_last_n_steps", "save_last_n_epochs"):
                    value = training.pop(legacy, None)
                    if value is not None and training.get("save_last_n_checkpoints") is None:
                        training["save_last_n_checkpoints"] = value
                data["training"] = training

            model_dir = data.get("model_dir") or None
            default_ltx = data.get("default_ltx2_checkpoint") or default_ltx2_checkpoint_path(model_dir)
            default_gemma = data.get("default_gemma_root") or default_gemma_root_path(model_dir)
            data["default_ltx2_checkpoint"] = default_ltx
            data["default_gemma_root"] = default_gemma

            full_finetune = data.get("full_finetune")
            if isinstance(full_finetune, dict):
                full_finetune = dict(full_finetune)
                if not full_finetune.get("output_dir"):
                    full_finetune["output_dir"] = get_ltx2_training_output_dir_default()
                # Same safe model-retention fold as the training section above.
                for legacy in ("save_last_n_steps", "save_last_n_epochs"):
                    value = full_finetune.pop(legacy, None)
                    if value is not None and full_finetune.get("save_last_n_checkpoints") is None:
                        full_finetune["save_last_n_checkpoints"] = value
                data["full_finetune"] = full_finetune

            for section_name in ("caching", "training", "full_finetune", "remote_stage_server", "inference"):
                section = data.get(section_name)
                if section is None:
                    section = {}
                elif not isinstance(section, dict):
                    continue
                else:
                    section = dict(section)

                if section_name in ("training", "full_finetune"):
                    legacy_int4_base = bool(section.pop("int4_convrot_base", False))
                    legacy_int4_dynamic = bool(section.pop("int4_convrot_dynamic", False))
                    if legacy_int4_base and legacy_int4_dynamic:
                        raise ValueError(
                            f"{section_name}.int4_convrot_base and {section_name}.int4_convrot_dynamic are mutually exclusive"
                        )
                    if section_name == "full_finetune" and (legacy_int4_base or legacy_int4_dynamic):
                        raise ValueError(
                            "full_finetune legacy INT4 ConvRot fields are unsupported because W4A8 requires LoRA training; "
                            "move this configuration to the training section"
                        )
                    if (legacy_int4_base or legacy_int4_dynamic) and (bool(section.get("w4a4g4")) or bool(section.get("w4a4g8"))):
                        raise ValueError(
                            f"{section_name} legacy INT4 ConvRot fields select W4A8 and cannot be combined with w4a4g4 or w4a4g8"
                        )
                    if legacy_int4_base or legacy_int4_dynamic:
                        section["w4a8"] = True

                if section_name == "training" and source_version < 3:
                    for key, historical_default in (
                        ("self_flow_student_block_ratio", 0.3),
                        ("self_flow_teacher_block_ratio", 0.7),
                    ):
                        value = section.get(key)
                        try:
                            is_historical_default = value is not None and float(value) == historical_default
                        except (TypeError, ValueError):
                            is_historical_default = False
                        if is_historical_default:
                            section.pop(key, None)

                if section_name in ("training", "full_finetune") and not section.get("output_dir"):
                    section["output_dir"] = get_ltx2_training_output_dir_default()
                if not section.get("ltx2_checkpoint"):
                    section["ltx2_checkpoint"] = default_ltx
                if (
                    section_name in ("caching", "training", "full_finetune", "inference")
                    and not section.get("gemma_root")
                    and not section.get("gemma_safetensors")
                ):
                    section["gemma_root"] = default_gemma
                if section_name == "training":
                    has_old_sampling_values = any(
                        key in section and section.get(key) is not None for key in ("height", "width", "sample_num_frames")
                    )
                    if has_old_sampling_values and "sample_sampling_preset" not in section:
                        section["sample_sampling_preset"] = "legacy"
                elif section_name == "inference":
                    has_old_generation_values = any(
                        key in section and section.get(key) is not None
                        for key in ("height", "width", "frame_count", "frame_rate", "sample_steps", "guidance_scale")
                    )
                    if has_old_generation_values and "sampling_preset" not in section:
                        section["sampling_preset"] = "legacy"
                data[section_name] = section
            data["version"] = max(source_version, 5)
        return data

    def save(self, path: Optional[Path] = None):
        p = path or Path(self.project_dir) / "project.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ProjectConfig":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
