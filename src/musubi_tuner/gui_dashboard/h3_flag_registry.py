"""H3 dashboard controls, grouped by ProjectConfig section and UI visibility.

Each group lists real schema fields. The CLI name defaults to the field name,
except for the explicit aliases and dashboard-only controls below.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from functools import lru_cache

from .h3_fft_advanced import H3_FFT_ADVANCED_FLAGS

_TIERS = ("basic", "advanced", "research")
_CONFIG_SECTIONS = {"training": "training", "full_finetune": "h3_full_finetune", "caching": "caching", "inference": "inference"}


def _adapter(mode: str, **options) -> dict:
    return {
        "training": {
            "model_type": "minimax_h3",
            "h3_training_type": "lora",
            "h3_training_mode": mode,
            "network_dim": 16,
            "network_alpha": 16,
            "learning_rate": 1e-4,
            "gradient_checkpointing": True,
            "blocks_to_swap": 40,
            "block_swap_h2d_only": True,
            "block_swap_granularity": "block",
            "h3_frozen_nvfp4": False,
            "h3_frozen_nvfp4_file": None,
            **options,
        },
        "caching": {"model_type": "minimax_h3", "h3_task": mode},
    }


H3_PRESETS = [
    {
        "id": "lossless_bf16_5090",
        "label": "Lossless BF16 5090",
        "target_surface": "full_finetune",
        "description": "Compiled dense BF16 FL2VA with a pinned three-slot split swap ring, BF16 TMA weight gradients, and attention + linear caches for RTX 5090. Requires ample host RAM.",
        "patch": {
            "full_finetune": {"backend": "minimax_h3"},
            "h3_full_finetune": {
                "model_type": "minimax_h3",
                "h3_training_mode": "fl2va",
                "full_bf16": True,
                "output_dir": "output/full",
                "blocks_to_swap": 47,
                "use_pinned_memory_for_block_swap": True,
                "block_swap_trainable_ring": True,
                "block_swap_ring_size": 3,
                "h3_split_trainable_ring": True,
                "h3_defer_ring_writeback": True,
                "block_swap_pin_pool_blocks": 3,
                "h3_checkpoint_keep": "none",
                "h3_linear_cache_blocks": 44,
                "h3_linear_cache_mode": "all",
                "h3_linear_cache_max_ram_gib": 28.0,
                "h3_bf16_tma_dw": True,
                "h3_attention_mxfp8": "off",
                "h3_quartet2_ffn": False,
                "h3_quartet2_mxfp8_tail": 0,
                "h3_quartet2_bf16_tail": 0,
                "h3_pack_clips": False,
                "h3_pack_tokens": 0,
                "adafactor_triton": True,
                "h3_advanced_options": "--compile --h3_varlen_padding --h3_attention_cache_blocks 46",
            },
            "caching": {"model_type": "minimax_h3", "h3_task": "fl2va"},
        },
    },
    {
        "id": "fast_mixed_5090",
        "label": "Fast Mixed Precision 5090",
        "target_surface": "full_finetune",
        "description": "Experimental SM120 dense FL2VA with Quartet-II NVFP4 FFN, 10-block MXFP8 FFN tail, MXFP8 attention forward/dX/dW, and compiled attention caching. Validate quality before adopting.",
        "patch": {
            "full_finetune": {"backend": "minimax_h3"},
            "h3_full_finetune": {
                "model_type": "minimax_h3",
                "h3_training_mode": "fl2va",
                "full_bf16": True,
                "output_dir": "output/full",
                "blocks_to_swap": 47,
                "use_pinned_memory_for_block_swap": True,
                "block_swap_trainable_ring": True,
                "block_swap_ring_size": 3,
                "h3_split_trainable_ring": True,
                "h3_defer_ring_writeback": True,
                "block_swap_pin_pool_blocks": 3,
                "h3_checkpoint_keep": "none",
                "h3_linear_cache_blocks": 0,
                "h3_linear_cache_max_ram_gib": 0.0,
                "h3_bf16_tma_dw": True,
                "h3_attention_mxfp8": "forward_dx_dw",
                "h3_quartet2_ffn": True,
                "h3_quartet2_mxfp8_tail": 10,
                "h3_quartet2_bf16_tail": 0,
                "h3_pack_clips": False,
                "h3_pack_tokens": 0,
                "adafactor_triton": True,
                "h3_advanced_options": "--compile --h3_varlen_padding --h3_attention_cache_blocks 46",
            },
            "caching": {"model_type": "minimax_h3", "h3_task": "fl2va"},
        },
    },
    {
        "id": "lora_nvfp4",
        "label": "LoRA NVFP4",
        "target_surface": "training",
        "description": "Compiled FL2VA LoRA with frozen NVFP4 base weights, Triton up-projection add, attention caching, and H2D block streaming.",
        "patch": _adapter(
            "fl2va",
            sdpa=True,
            flash_attn=False,
            flash3=False,
            flash4=False,
            h3_int8_attention="off",
            h3_frozen_nvfp4=True,
            h3_lora_triton_up_add=True,
            h3_attention_cache_blocks=46,
            h3_varlen_padding=True,
            compile=True,
            fp8_base=False,
            fp8_scaled=False,
            int8_convrot_base=False,
            h3_convrot_int8=False,
        ),
    },
    {
        "id": "fl2va_adapter",
        "label": "FL2VA Training Adapter",
        "target_surface": "training",
        "description": "Train a rank-16 LoRA with matching first/last-frame conditioning caches.",
        "patch": _adapter("fl2va"),
    },
    {
        "id": "ref2va_omni",
        "label": "Ref2VA Omni",
        "target_surface": "training",
        "description": "Train a rank-16 LoRA with Ref2VA Omni reference conditioning. Rebuild caches when changing modes.",
        "patch": _adapter("ref2va_omni"),
    },
]

_GROUPS = {
    "training": [
        ("basic", "model", "h3_training_type h3_training_mode h3_model"),
        ("basic", "data", "dataset_config"),
        ("basic", "adapters", "network_dim network_alpha"),
        ("basic", "optimization", "learning_rate max_train_steps max_train_epochs gradient_accumulation_steps"),
        ("basic", "output", "output_dir output_name save_every_n_epochs save_every_n_steps"),
        ("basic", "sampling", "sample_every_n_steps sample_every_n_epochs"),
        ("advanced", "model", "model_type h3_audio_only_spatial_tokens vae_dtype"),
        (
            "advanced",
            "conditioning",
            "h3_ref_visual_token_compress_mode h3_ref_visual_token_keep_ratio "
            "h3_ref_qwen_visual_keep_ratio h3_ref_vae_visual_keep_ratio "
            "h3_one_frame h3_reference_route h3_target_noise_coupling h3_image_timestep_sampling "
            "h3_caption_dropout_rate h3_observed_modality h3_image_flow_shift h3_extension_video_frames "
            "h3_extension_audio_latents h3_extension_route h3_extension_probability h3_keyframe_anchors "
            "h3_keyframe_random_count h3_guide_specs h3_mask_mode h3_mask_audio h3_mask_min_fraction "
            "h3_mask_max_fraction h3_mask_probability reference_image_short_edge reference_image_size_mode "
            "reference_image_max_pixels reference_video_short_edge reference_video_max_pixels reference_video_fps "
            "h3_reference_video_stride_rope h3_max_caption_tokens h3_qwen_control_dropout_rate",
        ),
        (
            "advanced",
            "output",
            "resume_as_new_shard save_request_file save_and_stop_request_file save_last_n_checkpoints "
            "async_checkpoint_save save_state save_state_on_train_end no_metadata resume autoresume "
            "training_comment metadata_title metadata_author metadata_description metadata_license metadata_tags "
            "metadata_reso metadata_arch huggingface_repo_id huggingface_repo_type huggingface_path_in_repo "
            "huggingface_repo_visibility save_state_to_huggingface resume_from_huggingface async_upload "
            "save_precision",
        ),
        (
            "advanced",
            "adapters",
            "h3_learned_context_init h3_learned_context_init_prompt h3_learned_context_composition "
            "h3_learned_context_learning_rate h3_overlay_weights h3_overlay_weights_multiplier "
            "h3_overlay_training_only h3_base_weights_runtime_attach network_dropout "
            "scale_weight_norms base_weights base_weights_multiplier rank_dropout module_dropout",
        ),
        (
            "advanced",
            "objectives",
            "h3_loss_balance h3_video_loss_weight h3_audio_loss_weight h3_spatial_density_jitter h3_shift_video "
            "h3_shift_audio h3_sigma_sqrt_max_weight h3_frame_sigma_jitter h3_loss_mask_normalization "
            "h3_timestep_sampling weighting_scheme sigmoid_scale logit_mean logit_std mode_scale min_timestep "
            "max_timestep preserve_distribution_shape num_timestep_buckets show_timesteps",
        ),
        (
            "advanced",
            "runtime",
            "h3_batched_microbatch h3_int8_attention h3_fp8_quantization_mode h3_fp8_scaled_mm h3_frozen_nvfp4 h3_frozen_nvfp4_file "
            "h3_compile_attention fp8_base fp8_scaled flash_attn flash3 flash4 sdpa compile compile_backend "
            "compile_mode compile_dynamic compile_fullgraph compile_fallback_to_eager",
        ),
        (
            "research",
            "objectives",
            "h3_timestep_focus_min h3_timestep_focus_max h3_timestep_focus_probability "
            "h3_guidance_distillation_scale h3_guidance_scale_range h3_guidance_distillation_probability "
            "h3_guidance_loss_form h3_guidance_loss_schedule h3_guidance_null_source h3_null_anchor_reuse_empty "
            "h3_null_anchor_shared_draws h3_guidance_cfg_zero h3_base_preservation_loss_weight "
            "h3_base_preservation_probability h3_audio_preservation_loss_weight h3_audio_preservation_probability "
            "h3_audio_preservation_frames h3_soar_weight h3_soar_aux_points h3_soar_rollout_steps "
            "h3_teacher_matching h3_teacher_conditions h3_teacher_condition_sigma_min "
            "h3_teacher_condition_sigma_max h3_teacher_loss_mag_weight h3_teacher_loss_dc_weight "
            "h3_teacher_preservation_weight h3_field_preservation_weight h3_field_preservation_steps "
            "h3_projection_scale h3_repair_reference h3_repair_scale h3_repair_reference_weight "
            "h3_repair_null_anchor_weight h3_repair_preservation_probability h3_repair_caption_anchors "
            "h3_repair_caption_probability h3_repair_sigma_weight h3_repair_target_multiplier h3_reamplify_scale "
            "h3_reamplify_after h3_reamplify_probability h3_dop_loss_weight h3_dop_probability h3_dop_trigger "
            "h3_dop_class_prompt h3_dop_caption_mode h3_two_teacher_weights h3_two_teacher_multiplier "
            "h3_two_teacher_loss_weight h3_two_teacher_bare_weight h3_two_teacher_data_weight "
            "h3_two_teacher_sigma_min h3_dop_sigma_min h3_two_teacher_snapshot_step h3_guidance_audio_scale "
            "h3_cfg_consistency_weight h3_cfg_consistency_probability h3_cfg_consistency_video_scale "
            "h3_cfg_consistency_audio_scale h3_cfg_consistency_staged h3_cfg_consistency_target "
            "h3_cfg_consistency_normalize h3_cfg_consistency_fm_weight h3_cfg_consistency_empty_fm_weight "
            "h3_cfg_consistency_detach_empty h3_attn_vid_iso_weight h3_attn_vid_iso_qkv_out_weights "
            "h3_attn_vid_iso_blocks h3_attn_vid_iso_max_tokens h3_attn_vid_iso_out_mode h3_attn_vid_iso_loss_mode "
            "h3_attn_vid_iso_empty_text_weight h3_rollout_supervision h3_rollout_teacher_config "
            "h3_rollout_teacher_privilege h3_rollout_probability h3_rollout_steps h3_rollout_window "
            "h3_rollout_stop_shifted h3_rollout_fused_teacher h3_rollout_inactive_supervision "
            "h3_rollout_inactive_weight h3_rollout_inactive_probability h3_teacher_ema_decay "
            "h3_rollout_teacher_match_sigma_max h3_rollout_teacher_match_dc_weight "
            "h3_rollout_teacher_match_mag_weight h3_rollout_teacher_match_preservation_weight "
            "h3_rollout_teacher_magnitude_weight h3_rollout_field_floor h3_guidance_scale_sigma_max "
            "h3_measured_variance_weighting h3_measured_variance_weight_max h3_rollout_stop_min h3_rollout_prefix "
            "h3_rollout_null_anchor_weight h3_rollout_field_cap h3_rollout_field_floor_direction "
            "h3_rollout_field_floor_sigma_max h3_rollout_field_floor_sigma_min h3_guidance_null_anchor_weight_end "
            "h3_guidance_null_anchor_weight h3_guidance_null_anchor_probability h3_guidance_null_anchor_sigma_min "
            "h3_sparse_router h3_sparse_exact_blocks h3_sparse_temporal_radius h3_sparse_data_path "
            "h3_sparse_teacher_loss_weight h3_sparse_teacher_only h3_sparse_teacher_eval_only "
            "h3_sparse_teacher_budgets h3_sparse_teacher_budget_offset crepa crepa_args crepa_mode "
            "crepa_student_block_idx h3_crepa_teacher_block_idx crepa_dino_model crepa_lambda",
        ),
        (
            "research",
            "model",
            "h3_fuse_frozen_teachers h3_adaln_rank h3_miowtion_predictor h3_miowtion_backend h3_train_sigma_bins",
        ),
        (
            "advanced",
            "validation",
            "h3_validate_without_overlay h3_validation_field_probe h3_validation_rollout_probe "
            "h3_validation_rollout_stop h3_validation_multipliers h3_validate_ema "
            "h3_validation_bare_dataset_config h3_validation_std validate_every_n_steps validate_every_n_epochs "
            "validation_dataset_config validate_at_start validation_seed validation_timestep_bins "
            "validation_min_timestep validation_max_timestep max_validation_items",
        ),
        (
            "research",
            "runtime",
            "h3_attn_auto_dispatch h3_attn_autotune h3_fused_qk_norm_rope h3_fused_indexed_adaln h3_fused_swiglu "
            "h3_convrot_int8_fused_bf16_dequant h3_convrot_int8 h3_convrot_int8_fwd h3_convrot_int8_bwd "
            "h3_convrot_int8_lora_fused h3_varlen_padding h3_fused_elementwise h3_fused_trainable_adaln h3_block_sparse_kv_fraction "
            "h3_block_sparse_threshold h3_block_sparse_start_block h3_block_sparse_block_shape int8_convrot_base "
            "inductor_config compile_cache_size_limit compile_auto_cache_size_limit cuda_allow_tf32 "
            "cuda_cudnn_benchmark ddp_timeout ddp_gradient_as_bucket_view ddp_static_graph "
            "dynamo_backend dynamo_mode dynamo_dynamic dynamo_fullgraph",
        ),
        (
            "research",
            "adapters",
            "h3_lora_token_refiner h3_lora_fused_bf16 h3_lora_owned_2d h3_lora_targets h3_lora_lr_multipliers "
            "h3_lora_triton_up_add h3_adapter_ema_decay h3_adapter_stats_every h3_adapter_prompt_only "
            "network_args network_weights dim_from_weights",
        ),
        ("research", "memory", "h3_activation_offload_growth_mib h3_swiglu_chunk_rows h3_attention_cache_blocks"),
        (
            "advanced",
            "memory",
            "h3_gradient_checkpointing_blocks h3_gradient_checkpointing_swapped "
            "h3_gradient_checkpointing_cpu_offload_pin_memory h3_reusable_activation_offload "
            "block_swap_pin_pool_blocks h3_checkpoint_keep blocks_to_swap gradient_checkpointing "
            "gradient_checkpointing_cpu_offload gradient_checkpointing_cpu_offload_dtype blockwise_checkpointing "
            "use_pinned_memory_for_block_swap block_swap_h2d_only block_swap_ring_size block_swap_granularity",
        ),
        (
            "advanced",
            "sampling",
            "h3_sample_keep_dit_resident h3_async_sample_vae_device h3_sample_vae_queue_dir seed sample_prompts sample_prompts_text sample_at_first",
        ),
        (
            "advanced",
            "optimization",
            "h3_token_refiner_lr_scale h3_adafactor_triton optimizer_type lr_scheduler lr_warmup_steps "
            "lr_decay_steps lr_scheduler_num_cycles lr_scheduler_power lr_scheduler_min_lr_ratio "
            "lr_scheduler_type lr_scheduler_timescale max_grad_norm",
        ),
        (
            "advanced",
            "diagnostics",
            "h3_log_step_telemetry h3_nan_guard log_with logging_dir log_prefix log_tracker_name "
            "log_tracker_config log_config wandb_run_name log_cuda_memory_every_n_steps log_grad_metrics",
        ),
        ("research", "diagnostics", "h3_profile_steps h3_term_grad_every"),
        ("research", "overrides", "config_file accelerate_extra_args extra_args"),
        ("research", "optimization", "h3_fused_backward_pass optimizer_args lr_scheduler_args"),
        (
            "advanced",
            "data",
            "disable_numpy_memmap max_data_loader_n_workers persistent_data_loader_workers dataloader_pin_memory "
            "dataloader_prefetch_factor",
        ),
    ],
    "full_finetune": [
        ("advanced", "model", "model_type"),
        ("basic", "model", "h3_model h3_training_mode"),
        ("advanced", "objectives", "h3_loss_balance h3_timestep_sampling"),
        ("research", "overrides", "h3_advanced_options"),
        (
            "advanced",
            "memory",
            "h3_linear_cache_blocks h3_linear_cache_mode h3_linear_cache_max_ram_gib h3_checkpoint_keep "
            "blocks_to_swap use_pinned_memory_for_block_swap block_swap_ring_size block_swap_trainable_ring "
            "h3_split_trainable_ring h3_defer_ring_writeback block_swap_pin_pool_blocks h3_short_batch_swap "
            "h3_short_batch_max_latent_frames",
        ),
        ("research", "runtime", "h3_bf16_tma_dw h3_quartet2_ffn h3_quartet2_backward h3_quartet2_bf16_tail h3_quartet2_mxfp8_tail"),
        ("research", "model", "h3_freeze_blocks h3_freeze_params"),
        ("advanced", "conditioning", "h3_one_frame"),
        ("basic", "data", "dataset_config"),
        ("basic", "optimization", "learning_rate max_train_steps gradient_accumulation_steps"),
        ("research", "optimization", "optimizer_args h3_apollo_mini"),
        ("advanced", "optimization", "lr_scheduler lr_warmup_steps adafactor_triton"),
        ("advanced", "runtime", "full_bf16 h3_attention_mxfp8"),
        ("research", "objectives", "h3_multi_timestep_per_clip h3_sequential_draws h3_pack_clips h3_pack_tokens h3_immiscible"),
        ("advanced", "output", "mem_eff_save skip_final_save save_state resume resume_from_huggingface autoresume"),
        ("basic", "output", "output_dir output_name save_every_n_steps"),
        ("advanced", "sampling", "sample_prompts h3_async_sample_vae_device h3_sample_vae_queue_dir"),
        ("basic", "sampling", "sample_every_n_steps"),
        ("advanced", "validation", "validation_dataset_config validate_at_start validate_every_n_steps"),
    ],
    "inference": [
        (
            "advanced",
            "model",
            "model_type h3_text_encoder_quantization h3_text_encoder_quantization_inherit h3_dtype h3_video_shift "
            "h3_audio_shift device",
        ),
        ("basic", "model", "h3_model h3_text_encoder h3_tokenizer h3_video_vae h3_audio_vae"),
        (
            "advanced",
            "memory",
            "h3_text_encoder_blocks_to_stream h3_text_encoder_blocks_to_stream_inherit h3_blocks_to_swap "
            "h3_block_swap_h2d_only h3_block_swap_ring_size h3_block_swap_granularity "
            "h3_use_pinned_memory_for_block_swap",
        ),
        (
            "advanced",
            "runtime",
            "h3_nvfp4_scaled_mm h3_compile h3_compile_backend h3_compile_mode h3_compile_dynamic "
            "h3_compile_fullgraph h3_compile_fallback_to_eager fp8_base",
        ),
        (
            "advanced",
            "conditioning",
            "h3_text_visual_max_pixels h3_text_visual_max_tokens h3_image_mode h3_image_frame_count h3_one_frame h3_condition_images "
            "h3_one_frame_options h3_first_frame h3_last_frame h3_reference_image h3_reference_video "
            "h3_reference_audio h3_keyframes h3_reference_image_short_edge h3_reference_image_size_mode "
            "h3_reference_image_max_pixels h3_reference_video_short_edge h3_reference_video_max_pixels "
            "h3_reference_video_fps h3_reference_video_stride_rope h3_guide_images h3_guide_videos "
            "h3_ref_visual_token_compress_mode h3_ref_visual_token_keep_ratio "
            "h3_ref_qwen_visual_keep_ratio h3_ref_vae_visual_keep_ratio "
            "h3_guide_audios h3_target_noise_coupling h3_reference_route",
        ),
        (
            "advanced",
            "sampling",
            "h3_select_frame h3_duration h3_ratio h3_sampler h3_base_schedule h3_sde_eta h3_res_c2 "
            "h3_latent_upscaler h3_latent_upscale_scale h3_first_pass_scale h3_first_pass_steps "
            "h3_second_pass_strength h3_first_pass_lora from_file seed",
        ),
        ("basic", "sampling", "h3_frame_count prompt height width sample_steps"),
        (
            "research",
            "runtime",
            "h3_int8_convrot_base h3_compile_cache_size_limit h3_compile_auto_cache_size_limit h3_inductor_config "
            "h3_fused_qk_norm_rope",
        ),
        ("advanced", "adapters", "h3_learned_contexts h3_learned_context_composition h3_learned_context_multipliers"),
        ("advanced", "objectives", "h3_null_guidance_scale"),
        ("advanced", "diagnostics", "h3_inspect"),
        ("advanced", "adapters", "lora_weight lora_multiplier"),
        ("basic", "output", "output_dir output_name"),
        ("research", "overrides", "extra_args"),
    ],
    "caching": [
        (
            "advanced",
            "model",
            "model_type h3_text_encoder_dtype h3_text_encoder_quantization vae_dtype device disable_cudnn_backend",
        ),
        ("basic", "model", "h3_model h3_video_vae h3_audio_vae h3_text_encoder h3_tokenizer h3_task"),
        ("advanced", "memory", "h3_text_encoder_blocks_to_stream"),
        ("advanced", "runtime", "h3_nvfp4_scaled_mm"),
        (
            "advanced",
            "conditioning",
            "h3_text_visual_max_pixels h3_text_visual_max_tokens h3_image_mode h3_image_frame_count h3_one_frame "
            "h3_reference_image_short_edge h3_reference_image_size_mode h3_reference_image_max_pixels "
            "h3_reference_video_short_edge h3_reference_video_max_pixels h3_reference_video_fps "
            "h3_max_caption_tokens h3_keyframe_visuals h3_reference_route h3_qwen_control_dropout",
        ),
        (
            "advanced",
            "data",
            "h3_cache_guidance_empty h3_num_shards h3_shard_index latent_cache_dtype skip_existing faster_check "
            "faster_check_samples keep_cache num_workers",
        ),
        ("research", "objectives", "h3_dop_trigger h3_dop_class_prompt h3_dop_caption_mode h3_teacher_conditions"),
        ("advanced", "objectives", "h3_loss_mask_pooling"),
        ("basic", "data", "cache_batch_size"),
        ("advanced", "diagnostics", "debug_mode console_width console_back console_num_images"),
        ("research", "overrides", "cache_latents_extra_args cache_text_extra_args"),
    ],
}

_CLI_ALIASES = {
    "training": {
        "h3_training_type": "",
        "h3_model": "dit",
        "model_type": "",
        "h3_one_frame": "one_frame",
        "h3_learned_context_learning_rate": "learning_rate",
        "h3_nan_guard": "no_h3_nan_guard",
        "fp8_scaled": "fp8_base",
        "h3_fused_backward_pass": "fused_backward_pass",
        "h3_adafactor_triton": "adafactor_triton",
        "rank_dropout": "network_args",
        "module_dropout": "network_args",
        "h3_timestep_sampling": "timestep_sampling",
        "blockwise_checkpointing": "gradient_checkpointing",
        "sample_prompts_text": "sample_prompts",
        "crepa_args": "crepa",
        "crepa_mode": "crepa",
        "crepa_student_block_idx": "crepa",
        "h3_crepa_teacher_block_idx": "crepa",
        "crepa_dino_model": "crepa",
        "crepa_lambda": "crepa",
        "accelerate_extra_args": "",
        "extra_args": "",
    },
    "full_finetune": {
        "model_type": "",
        "h3_model": "dit",
        "h3_advanced_options": "",
        "h3_one_frame": "one_frame",
        "h3_timestep_sampling": "timestep_sampling",
        "h3_short_batch_max_latent_frames": "h3_short_batch_swap",
    },
    "inference": {
        "model_type": "",
        "h3_model": "model",
        "h3_text_encoder": "text_encoder",
        "h3_tokenizer": "tokenizer",
        "h3_video_vae": "vae",
        "h3_audio_vae": "audio_vae",
        "h3_text_encoder_quantization": "text_encoder_quantization",
        "h3_text_encoder_quantization_inherit": "",
        "h3_text_encoder_blocks_to_stream_inherit": "",
        "h3_one_frame": "one_frame",
        "h3_condition_images": "condition_image",
        "h3_one_frame_options": "one_frame",
        "h3_frame_count": "frame_count",
        "h3_duration": "duration",
        "h3_ratio": "ratio",
        "h3_first_frame": "first_frame",
        "h3_last_frame": "last_frame",
        "h3_reference_image": "reference_image",
        "h3_reference_video": "reference_video",
        "h3_reference_audio": "reference_audio",
        "h3_keyframes": "keyframe",
        "h3_reference_image_short_edge": "reference_image_short_edge",
        "h3_reference_image_size_mode": "reference_image_size_mode",
        "h3_reference_image_max_pixels": "reference_image_max_pixels",
        "h3_reference_video_short_edge": "reference_video_short_edge",
        "h3_reference_video_max_pixels": "reference_video_max_pixels",
        "h3_reference_video_fps": "reference_video_fps",
        "h3_guide_images": "guide_image",
        "h3_guide_videos": "guide_video",
        "h3_guide_audios": "guide_audio",
        "h3_dtype": "dtype",
        "h3_int8_convrot_base": "int8_convrot_base",
        "h3_blocks_to_swap": "blocks_to_swap",
        "h3_block_swap_h2d_only": "block_swap_h2d_only",
        "h3_block_swap_ring_size": "block_swap_ring_size",
        "h3_block_swap_granularity": "block_swap_granularity",
        "h3_use_pinned_memory_for_block_swap": "use_pinned_memory_for_block_swap",
        "h3_compile": "compile",
        "h3_compile_backend": "compile_backend",
        "h3_compile_mode": "compile_mode",
        "h3_compile_dynamic": "compile_dynamic",
        "h3_compile_fullgraph": "compile_fullgraph",
        "h3_compile_cache_size_limit": "compile_cache_size_limit",
        "h3_compile_auto_cache_size_limit": "compile_auto_cache_size_limit",
        "h3_compile_fallback_to_eager": "compile_fallback_to_eager",
        "h3_inductor_config": "inductor_config",
        "h3_sampler": "sampler",
        "h3_base_schedule": "base_schedule",
        "h3_sde_eta": "sde_eta",
        "h3_video_shift": "video_shift",
        "h3_audio_shift": "audio_shift",
        "h3_res_c2": "res_c2",
        "h3_learned_contexts": "h3_learned_context",
        "h3_learned_context_multipliers": "h3_learned_context_multiplier",
        "h3_inspect": "inspect",
        "h3_latent_upscaler": "latent_upscaler",
        "h3_latent_upscale_scale": "latent_upscale_scale",
        "h3_first_pass_scale": "first_pass_scale",
        "h3_first_pass_steps": "first_pass_steps",
        "h3_second_pass_strength": "second_pass_strength",
        "h3_first_pass_lora": "first_pass_lora",
        "output_dir": "output",
        "output_name": "output",
        "sample_steps": "steps",
        "extra_args": "",
    },
    "caching": {
        "model_type": "",
        "h3_model": "",
        "h3_video_vae": "vae",
        "h3_audio_vae": "audio_vae",
        "h3_text_encoder": "text_encoder",
        "h3_tokenizer": "tokenizer",
        "h3_task": "task",
        "h3_text_encoder_dtype": "text_encoder_dtype",
        "h3_text_encoder_quantization": "text_encoder_quantization",
        "h3_one_frame": "one_frame",
        "h3_cache_guidance_empty": "cache_guidance_empty",
        "h3_reference_image_short_edge": "reference_image_short_edge",
        "h3_reference_image_size_mode": "reference_image_size_mode",
        "h3_reference_image_max_pixels": "reference_image_max_pixels",
        "h3_reference_video_short_edge": "reference_video_short_edge",
        "h3_reference_video_max_pixels": "reference_video_max_pixels",
        "h3_reference_video_fps": "reference_video_fps",
        "h3_teacher_conditions": "teacher_conditions",
        "h3_num_shards": "num_shards",
        "h3_shard_index": "shard_index",
        "cache_batch_size": "batch_size",
        "cache_latents_extra_args": "",
        "cache_text_extra_args": "",
    },
}

_LABELS = {
    "h3_model": "DiT checkpoint",
    "h3_training_type": "Training method",
    "h3_training_mode": "Conditioning mode",
    "network_dim": "LoRA rank",
    "network_alpha": "LoRA alpha",
    "dataset_config": "Dataset TOML",
    "output_dir": "Output directory",
    "gradient_accumulation_steps": "Gradient accumulation steps",
    "sample_steps": "Sampling steps",
    "h3_nan_guard": "NaN guard",
}
_TERMS = {
    word.lower(): word
    for word in "LoRA DiT VAE BF16 FP8 NVFP4 INT8 ConvRot CFG DDP CUDA LR EMA QKV RMS TF32 CPU H2D SDPA RoPE".split()
}

_HINTS = {
    "h3_training_type": "Choose LoRA, learned context or slider training.",
    "h3_training_mode": "Match FL2VA, Ref2VA or Ref2VA Omni to the text cache task.",
    "h3_model": "Path to the MiniMax H3 transformer checkpoint.",
    "dataset_config": "Use a dataset TOML or leave blank to export the project datasets. Set batch size per dataset.",
    "network_dim": "Rank of the trainable LoRA matrices.",
    "network_alpha": "Scale LoRA updates relative to the rank.",
    "learning_rate": "Base optimizer step size before scheduling.",
    "max_train_epochs": "When set, the epoch limit takes precedence over the step limit.",
    "max_train_steps": "Maximum optimizer updates when no epoch limit is set.",
    "gradient_accumulation_steps": "Accumulate this many microbatches before updating the weights.",
    "output_dir": "Directory for generated files.",
    "output_name": "Base name for generated files.",
    "sample_every_n_epochs": "Generate samples at this epoch interval using the configured prompts.",
    "sample_every_n_steps": "Generate samples at this step interval using the configured prompts.",
    "save_every_n_epochs": "Write a checkpoint at this epoch interval.",
    "save_every_n_steps": "Write a checkpoint at this optimizer step interval.",
    "blocks_to_swap": "Number of transformer blocks to stream from host memory.",
    "network_args": "Space-separated adapter options, including NoRA, SDS-LoRA and LoRA+.",
    "network_weights": "Initial adapter weights. For EVA, load the calibrated checkpoint and enable rank inference.",
    "dim_from_weights": "Infer the rank from the initial LoRA weights, including fixed-rank EVA checkpoints.",
    "h3_timestep_focus_probability": "Fraction of uniform video timesteps sampled inside the curriculum focus interval.",
    "h3_video_loss_weight": "Relative contribution of video targets to the training loss.",
    "h3_audio_loss_weight": "Relative contribution of audio targets to the training loss.",
    "h3_teacher_conditions": "Conditioning sources available to the teacher.",
    "h3_teacher_condition_sigma_min": "Lower noise bound for teacher conditioning.",
    "h3_teacher_condition_sigma_max": "Upper noise bound for teacher conditioning.",
    "h3_teacher_loss_mag_weight": "Weight of the teacher magnitude loss.",
    "h3_teacher_loss_dc_weight": "Weight of the teacher DC loss.",
    "h3_teacher_preservation_weight": "Weight of the teacher preservation term.",
    "h3_rollout_teacher_match_sigma_max": "Upper noise bound for teacher matching during rollout.",
    "h3_rollout_teacher_match_dc_weight": "DC loss contribution when matching teacher rollouts.",
    "h3_rollout_teacher_match_mag_weight": "Magnitude loss contribution when matching teacher rollouts.",
    "h3_rollout_teacher_match_preservation_weight": "Preservation loss contribution when matching teacher rollouts.",
    "h3_sparse_temporal_radius": "Temporal neighborhood for sparse attention.",
    "validate_every_n_steps": "Run validation at this optimizer step interval.",
    "validate_every_n_epochs": "Run validation at this epoch interval.",
    "validation_dataset_config": "Separate TOML for held-out data.",
    "validate_at_start": "Evaluate before the first optimizer update.",
    "validation_seed": "Seed for reproducible validation draws.",
    "validation_timestep_bins": "Number of timestep intervals for validation metrics.",
    "validation_min_timestep": "Lower bound of the validation timestep range.",
    "validation_max_timestep": "Upper bound of the validation timestep range.",
    "max_validation_items": "Limit the number of examples evaluated per validation pass.",
    "device": "Device used to run this command.",
    "h3_dtype": "Compute precision for generation.",
    "h3_blocks_to_swap": "Number of transformer blocks to stream from host memory.",
    "h3_block_swap_h2d_only": "Keep host weights and transfer them to the GPU on demand.",
    "h3_block_swap_ring_size": "Number of staging slots for block transfers.",
    "h3_block_swap_granularity": "Choose whole blocks or individual layers for streaming.",
    "h3_use_pinned_memory_for_block_swap": "Pin host buffers for asynchronous transfers.",
    "h3_compile_backend": "Backend used to compile the model.",
    "h3_compile_mode": "Compiler optimization mode.",
    "h3_compile_dynamic": "Control dynamic shape handling during compilation.",
    "h3_compile_fullgraph": "Require a single graph without graph breaks.",
    "h3_compile_fallback_to_eager": "Allow eager execution if compilation fails.",
    "h3_compile_cache_size_limit": "Maximum compiler cache entries.",
    "h3_compile_auto_cache_size_limit": "Adjust compiler cache capacity automatically.",
    "h3_inductor_config": "Inductor compiler overrides.",
    "h3_fused_qk_norm_rope": "Combine query and key normalization with rotary embeddings.",
    "h3_text_visual_max_pixels": "Pixel budget for visual inputs to the text encoder.",
    "h3_text_visual_max_tokens": "Total token budget for visual inputs to the text encoder.",
    "h3_image_frame_count": "Number of frames represented by an image.",
    "h3_first_frame": "Image to anchor the start of the clip.",
    "h3_last_frame": "Image to anchor the end of the clip.",
    "h3_reference_image": "Image path for reference conditioning.",
    "h3_reference_video": "Video path for reference conditioning.",
    "h3_reference_audio": "Audio path for reference conditioning.",
    "h3_reference_video_short_edge": "Resize the reference video to this short edge in pixels.",
    "h3_reference_video_max_pixels": "Pixel limit per reference video frame.",
    "h3_select_frame": "Choose a frame from the generated sequence.",
    "h3_duration": "Requested clip duration in seconds.",
    "h3_ratio": "Aspect ratio of the generated video.",
    "seed": "Random seed for reproducibility.",
    "prompt": "Describe the video and audio to generate.",
    "lora_weight": "Path to an adapter checkpoint for inference.",
    "lora_multiplier": "Scale the contribution of the loaded adapter.",
    "h3_text_encoder_dtype": "Precision for text encoding.",
    "vae_dtype": "Precision used by the autoencoder.",
    "disable_cudnn_backend": "Disable cuDNN during latent encoding.",
    "h3_video_vae": "Path to the video autoencoder.",
    "h3_audio_vae": "Path to the audio autoencoder.",
    "latent_cache_dtype": "Storage precision for cached latents, independent of VAE precision.",
    "h3_loss_mask_pooling": "How to reduce mask values to the latent grid.",
    "debug_mode": "Inspect dataset examples during caching.",
    "console_width": "Width of console previews.",
    "console_back": "Background for console previews.",
    "console_num_images": "Number of images in a console preview.",
    "extra_args": "Additional CLI arguments appended after dashboard options.",
    "accelerate_extra_args": "Additional arguments for the Accelerate launcher.",
    "h3_advanced_options": "Allowlisted full fine-tuning CLI overrides.",
    "cache_latents_extra_args": "Additional arguments for latent caching.",
    "cache_text_extra_args": "Additional arguments for text caching.",
    "h3_nan_guard": "Disable to emit --no_h3_nan_guard.",
    "h3_text_encoder_quantization_inherit": "Use the text cache quantization setting.",
    "h3_text_encoder_blocks_to_stream_inherit": "Use the text cache streaming setting.",
    "h3_short_batch_max_latent_frames": "Maximum latent frame count for short-batch swapping.",
    "model_type": "Select MiniMax H3 for this workflow.",
}


def _label(field: str) -> str:
    words = field.removeprefix("h3_").split("_")
    words[0] = _TERMS.get(words[0], words[0].capitalize())
    return _LABELS.get(field, " ".join(_TERMS.get(word, word) for word in words))


@lru_cache(maxsize=1)
def _cli_help() -> dict[str, dict[str, str]]:
    # These are the web-safe parsers. The latent cache entry point imports torch.
    from musubi_tuner.minimax_h3 import parsers

    result = {}
    for surface, factories in (
        ("training", (parsers.create_network_parser, parsers.create_learned_context_parser)),
        ("full_finetune", (parsers.create_fft_parser,)),
        ("inference", (parsers.create_inference_parser,)),
        ("caching", (parsers.create_text_cache_parser,)),
    ):
        hints = {}
        for factory in factories:
            for action in factory()._actions:
                if not action.help or action.help == argparse.SUPPRESS:
                    continue
                hint = action.help.split(" / ")[0].strip()
                if len(hint) > 160:
                    hint = hint[:157].rsplit(" ", 1)[0] + "..."
                for flag in action.option_strings:
                    hints.setdefault(flag, hint)
        result[surface] = hints
    return result


def _entry(surface: str, tier: str, section: str, field: str) -> dict:
    key = _CLI_ALIASES[surface].get(field, field)
    flag = f"--{key}" if key else ""
    config_section = _CONFIG_SECTIONS[surface]
    label = _label(field)
    hint = _HINTS.get(field) or _cli_help()[surface].get(flag) or f"{label} for {section}."
    entry = {
        "field": field,
        "cli_flag": flag,
        "surface": surface,
        "config_section": config_section,
        "section": section,
        "tier": tier,
        "label": label,
        "hint": hint,
        "preset_groups": [p["id"] for p in H3_PRESETS if field in p["patch"].get(config_section, {})],
    }
    if field == "h3_advanced_options":
        entry["cli_flags"] = list(H3_FFT_ADVANCED_FLAGS)
    return entry


def get_h3_metadata() -> dict:
    """Return a fresh JSON payload so callers can edit patches independently."""
    flags = [
        _entry(surface, tier, section, field)
        for surface, groups in _GROUPS.items()
        for tier, section, fields in groups
        for field in fields.split()
    ]
    return {
        "tiers": list(_TIERS),
        "flags": flags,
        "presets": deepcopy(H3_PRESETS),
        "sections": list(dict.fromkeys(item["section"] for item in flags)),
    }
