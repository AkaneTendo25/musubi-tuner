import argparse
import re
from pathlib import Path

import pytest

from musubi_tuner.gui_dashboard.h3_fft_advanced import H3_FFT_ADVANCED_FLAGS, parse_h3_fft_advanced
from musubi_tuner.gui_dashboard.h3_flag_registry import DENSE_CLI_ONLY, TRAINING_CLI_ONLY
from musubi_tuner.minimax_h3_train import create_parser as dense_parser
from musubi_tuner.minimax_h3_generate_video import create_parser as inference_parser
from musubi_tuner.minimax_h3_cache_latents import create_parser as latent_parser
from musubi_tuner.minimax_h3_cache_text_encoder_outputs import create_parser as text_parser
from musubi_tuner.gui_dashboard.command_builder import (
    build_cache_latents_cmd,
    build_cache_text_cmd,
    build_inference_cmd,
    build_training_cmd,
)
from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.gui_dashboard.validation import (
    validate_cache_latents_config,
    validate_cache_text_config,
    validate_full_finetune_config,
    validate_training_config,
)
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser


def _config(tmp_path: Path) -> ProjectConfig:
    config = ProjectConfig(project_dir=str(tmp_path))
    config.training.h3_model = "h3.safetensors"
    config.training.network_dim = 16
    config.caching.h3_video_vae = "vae.safetensors"
    config.caching.h3_audio_vae = "audio-vae.safetensors"
    config.caching.h3_text_encoder = "qwen.safetensors"
    config.caching.h3_tokenizer = "tokenizer"
    return config


def test_h3_loraplus_network_args_round_trip(tmp_path: Path) -> None:
    config = _config(tmp_path)
    for ratio in (0, 1, 2):
        option = f"loraplus_lr_ratio={ratio}"
        config.training.network_args = option
        restored = ProjectConfig.model_validate_json(config.model_dump_json())
        argv = build_training_cmd(restored)
        assert argv[argv.index("--network_args") + 1] == option


def test_h3_loss_balance_matches_dashboard_selection(tmp_path: Path) -> None:
    config = _config(tmp_path)
    for mode in ("modality", "token"):
        config.training.h3_loss_balance = mode
        argv = build_training_cmd(config)
        assert argv[argv.index("--h3_loss_balance") + 1] == mode


def test_every_new_h3_training_control_emits_its_flag(tmp_path: Path) -> None:
    config = _config(tmp_path)
    values = {
        "h3_lora_targets": "main_blocks",
        "h3_audio_only_spatial_tokens": True,
        "h3_loss_mask_normalization": "full",
        "h3_guidance_audio_scale": 2.0,
        "reference_video_fps": 12.0,
        "h3_max_caption_tokens": 256,
        "h3_qwen_control_dropout_rate": 0.2,
        "h3_validation_field_probe": True,
        "h3_validation_rollout_probe": 2,
        "h3_validation_rollout_stop": 0.6,
        "h3_profile_steps": 4,
        "h3_rollout_supervision": True,
        "h3_rollout_teacher_config": "teacher.toml",
        "h3_rollout_teacher_privilege": "caption",
        "h3_rollout_probability": 0.7,
        "h3_rollout_steps": 4,
        "h3_rollout_window": 2,
        "h3_rollout_stop_shifted": True,
        "h3_rollout_fused_teacher": True,
        "h3_rollout_teacher_magnitude_weight": 1.5,
        "h3_rollout_field_floor": 3.0,
        "h3_guidance_scale_sigma_max": 0.9,
        "h3_validation_multipliers": "1,2",
        "h3_adapter_ema_decay": 0.9,
        "h3_validate_ema": True,
        "h3_term_grad_every": 5,
        "h3_adapter_stats_every": 6,
        "h3_train_sigma_bins": True,
        "h3_validation_bare_dataset_config": "bare.toml",
        "h3_validation_std": True,
        "h3_adapter_prompt_only": True,
        "h3_measured_variance_weighting": "variance.json",
        "h3_measured_variance_weight_max": 5.0,
        "h3_rollout_stop_min": 0.1,
        "h3_rollout_prefix": "teacher",
        "h3_rollout_null_anchor_weight": 0.3,
        "h3_rollout_field_cap": 1.5,
        "h3_rollout_field_floor_direction": "teacher",
        "h3_rollout_field_floor_sigma_max": 0.8,
        "h3_rollout_field_floor_sigma_min": 0.3,
        "h3_guidance_null_anchor_weight_end": 0.2,
        "h3_guidance_null_anchor_weight": 0.3,
        "h3_guidance_null_anchor_probability": 0.5,
        "h3_guidance_null_anchor_sigma_min": 0.8,
        "h3_fused_trainable_adaln": True,
        "h3_fused_elementwise": True,
        "h3_null_anchor_reuse_empty": True,
        "h3_null_anchor_shared_draws": True,
        "h3_varlen_padding": True,
        "h3_sample_keep_dit_resident": True,
        "h3_lora_fused_bf16": True,
        "h3_compile_attention": "opaque",
        "h3_swiglu_chunk_rows": 1024,
        "h3_checkpoint_keep": "attention",
        "h3_attention_cache_blocks": 12,
        "h3_linear_cache_blocks": 24,
        "h3_linear_cache_mode": "all",
        "h3_linear_cache_dtype": "fp8",
        "h3_linear_cache_max_ram_gib": 4.5,
        "h3_frozen_nvfp4_compute": "mxfp8",
        "h3_miowtion_backend": "auto",
        "h3_block_sparse_kv_fraction": 0.5,
        "h3_block_sparse_threshold": 0.8,
        "h3_block_sparse_start_block": 10,
        "h3_block_sparse_block_shape": "1,8,16",
        "h3_field_preservation_weight": 0.2,
        "h3_field_preservation_steps": 8,
        "h3_projection_scale": 1.5,
        "h3_repair_reference": "caption",
        "h3_repair_scale": "1.5",
        "h3_repair_reference_weight": 0.1,
        "h3_repair_null_anchor_weight": 0.2,
        "h3_repair_preservation_probability": 0.25,
        "h3_repair_caption_anchors": 3,
        "h3_repair_caption_probability": 0.5,
        "h3_repair_sigma_weight": "1,2",
        "h3_repair_target_multiplier": "1,1,2",
        "h3_reamplify_scale": "2,3",
        "h3_reamplify_after": 10,
        "h3_reamplify_probability": 0.5,
        "h3_rollout_inactive_supervision": "teacher_match",
        "h3_rollout_inactive_weight": 0.7,
        "h3_rollout_inactive_probability": 0.6,
        "h3_teacher_ema_decay": 0.9,
        "h3_rollout_teacher_match_sigma_max": 0.7,
        "h3_rollout_teacher_match_dc_weight": 0.8,
        "h3_rollout_teacher_match_mag_weight": 0.9,
        "h3_rollout_teacher_match_preservation_weight": 1.2,
        "h3_base_weights_runtime_attach": True,
        "h3_sparse_router": "router.pt",
        "h3_sparse_exact_blocks": 4,
        "h3_sparse_temporal_radius": 1,
        "h3_sparse_data_path": "mapped_int64",
        "h3_sparse_teacher_loss_weight": 0.3,
        "h3_sparse_teacher_only": True,
        "h3_sparse_teacher_eval_only": True,
        "h3_sparse_teacher_budgets": "2,4",
        "h3_sparse_teacher_budget_offset": 1,
    }
    for name, value in values.items():
        setattr(config.training, name, value)
    command = build_training_cmd(config)
    assert not {f"--{name}" for name in values}.difference(command)


def test_h3_swapped_checkpointing_control_and_validation(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.training.h3_gradient_checkpointing_swapped = True

    report = validate_training_config(config)
    assert "training.h3_gradient_checkpointing_swapped" in report["field_errors"]

    config.training.gradient_checkpointing = True
    config.training.blocks_to_swap = 10
    report = validate_training_config(config)
    assert "training.h3_gradient_checkpointing_swapped" not in report["field_errors"]
    assert "--h3_gradient_checkpointing_swapped" in build_training_cmd(config)

    config.training.h3_gradient_checkpointing_blocks = 50
    report = validate_training_config(config)
    assert "training.h3_gradient_checkpointing_swapped" in report["field_errors"]


def test_new_h3_controls_are_present_in_training_ui() -> None:
    source = (Path(__file__).parents[1] / "src/musubi_tuner/gui_dashboard/frontend/src/routes/training/+page.svelte").read_text(
        encoding="utf-8"
    )
    for field in (
        "h3_null_anchor_reuse_empty",
        "h3_null_anchor_shared_draws",
        "h3_gradient_checkpointing_swapped",
        "h3_varlen_padding",
        "h3_sample_keep_dit_resident",
        "h3_lora_fused_bf16",
        "block_swap_pin_pool_blocks",
        "h3_cfg_consistency_weight",
        "h3_cfg_consistency_probability",
        "h3_cfg_consistency_video_scale",
        "h3_cfg_consistency_audio_scale",
        "h3_cfg_consistency_staged",
    ):
        assert f"training.{field}" in source
    _, h3_advanced_section = source.split('title="MiniMax H3 · Advanced options"', 1)
    assert 'fieldPath="training.network_args"' in h3_advanced_section.split("</FormGroup>", 1)[0]


def test_h3_lora_fused_bf16_metadata() -> None:
    args = create_parser().parse_args(["--sdpa", "--h3_lora_fused_bf16"])
    assert MiniMaxH3NetworkTrainer().extra_metadata(args)["ss_h3_lora_fused_bf16"] == "True"


def test_h3_cache_shards_emit_for_both_cache_commands(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.caching.model_type = "minimax_h3"
    config.caching.h3_num_shards = 4
    config.caching.h3_shard_index = 2

    for command in (build_cache_latents_cmd(config), build_cache_text_cmd(config)):
        assert command[command.index("--num_shards") + 1] == "4"
        assert command[command.index("--shard_index") + 1] == "2"


def test_h3_cache_shard_range_is_validated(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.caching.model_type = "minimax_h3"
    config.caching.h3_num_shards = 2
    config.caching.h3_shard_index = 2

    for report in (validate_cache_latents_config(config), validate_cache_text_config(config)):
        assert "caching.h3_shard_index" in report["field_errors"]

    source = (Path(__file__).parents[1] / "src/musubi_tuner/gui_dashboard/frontend/src/routes/caching/+page.svelte").read_text(
        encoding="utf-8"
    )
    assert "caching.h3_num_shards" in source
    assert "caching.h3_shard_index" in source


def test_h3_attention_and_fused_backward_controls(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.training.flash4 = True
    config.training.h3_fused_backward_pass = True
    config.training.h3_adafactor_triton = True
    config.training.optimizer_type = "Adafactor"
    config.training.max_grad_norm = 0
    config.training.h3_checkpoint_keep = "adaln"
    command = build_training_cmd(config)
    assert {"--flash4", "--fused_backward_pass", "--adafactor_triton", "--h3_checkpoint_keep"}.issubset(command)
    assert "--flash3" not in command
    assert "--sdpa" not in command
    assert command[command.index("--h3_checkpoint_keep") + 1] == "adaln"


def test_h3_fused_kernel_auto_and_explicit_opt_out(tmp_path: Path) -> None:
    config = _config(tmp_path)
    fields = ("h3_fused_qk_norm_rope", "h3_fused_indexed_adaln", "h3_fused_swiglu")
    command = build_training_cmd(config)
    for field in fields:
        assert getattr(config.training, field) is None
        assert f"--{field}" not in command
        assert f"--no_{field}" not in command

    for field in fields:
        setattr(config.training, field, False)
    command = build_training_cmd(config)
    for field in fields:
        assert f"--no_{field}" in command
        assert f"--{field}" not in command

    for field in fields:
        setattr(config.training, field, True)
    command = build_training_cmd(config)
    for field in fields:
        assert f"--{field}" in command
        assert f"--no_{field}" not in command


def test_h3_video_chunk_cache_directory(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.caching.model_type = "minimax_h3"
    assert "--h3_video_vae_chunk_cache_dir" not in build_cache_latents_cmd(config)
    config.caching.h3_video_vae_chunk_cache_dir = str(tmp_path / "vae chunks")
    assert _parsed(config, build_cache_latents_cmd, latent_parser).h3_video_vae_chunk_cache_dir == tmp_path / "vae chunks"


def test_h3_latent_cache_dtype_is_independent_of_vae_dtype(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.caching.model_type = "minimax_h3"
    config.caching.vae_dtype = "float32"
    config.caching.latent_cache_dtype = "bfloat16"
    command = build_cache_latents_cmd(config)
    assert command[command.index("--vae_dtype") + 1] == "float32"
    assert command[command.index("--latent_cache_dtype") + 1] == "bfloat16"

    config.caching.latent_cache_dtype = None
    assert "--latent_cache_dtype" not in build_cache_latents_cmd(config)


def test_h3_fused_backward_validation(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.training.model_type = "minimax_h3"
    config.training.h3_fused_backward_pass = True
    assert "training.h3_fused_backward_pass" in validate_training_config(config)["field_errors"]

    config.training.optimizer_type = "Adafactor"
    config.training.max_grad_norm = 0
    config.training.accelerate_extra_args = "--num_processes 2"
    assert "training.h3_fused_backward_pass" in validate_training_config(config)["field_errors"]

    config.training.accelerate_extra_args = "--num_processes 1"
    assert "training.h3_fused_backward_pass" not in validate_training_config(config)["field_errors"]
    config.training.h3_adafactor_triton = True
    config.training.h3_fused_backward_pass = False
    assert "training.h3_adafactor_triton" in validate_training_config(config)["field_errors"]


def test_every_new_h3_cache_and_inference_control_emits_its_flag(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.caching.h3_loss_mask_pooling = "average"
    config.caching.h3_reference_video_fps = 12.0
    config.caching.h3_max_caption_tokens = 256
    config.caching.h3_keyframe_visuals = "first,last"
    config.caching.h3_qwen_control_dropout = True
    latent, text = build_cache_latents_cmd(config), build_cache_text_cmd(config)
    assert {"--h3_loss_mask_pooling", "--reference_video_fps"}.issubset(latent)
    assert {"--reference_video_fps", "--h3_max_caption_tokens", "--h3_keyframe_visuals", "--h3_qwen_control_dropout"}.issubset(text)

    config.inference.h3_guide_images = "0:first.png 24:last.png"
    config.inference.h3_guide_videos = "0:guide.mp4"
    config.inference.h3_guide_audios = "0:guide.wav"
    config.inference.h3_learned_context_multipliers = "1.0 0.5"
    config.inference.h3_null_guidance_scale = 4.0
    config.inference.h3_inspect = True
    inference = build_inference_cmd(config)
    assert inference.count("--guide_image") == 2
    assert inference.count("--h3_learned_context_multiplier") == 2
    assert {"--guide_video", "--guide_audio", "--h3_null_guidance_scale", "--inspect"}.issubset(inference)


TRAIN_OPTIONS = set(
    """
adafactor_triton async_checkpoint_save async_upload audio_vae autoresume base_weights base_weights_multiplier
block_swap_granularity block_swap_h2d_only block_swap_pin_pool_blocks block_swap_ring_size blocks_to_swap compile
compile_auto_cache_size_limit compile_backend compile_cache_size_limit compile_dynamic compile_fallback_to_eager
compile_fullgraph compile_mode config_file crepa cuda_allow_tf32 cuda_cudnn_benchmark dataloader_pin_memory
dataloader_prefetch_factor dataset_config ddp_gradient_as_bucket_view ddp_static_graph ddp_timeout dim_from_weights
disable_numpy_memmap discrete_flow_shift dit dynamo_backend dynamo_dynamic dynamo_fullgraph dynamo_mode flash3 flash4
flash_attn fp8_base fused_backward_pass gradient_accumulation_steps gradient_checkpointing
gradient_checkpointing_cpu_offload gradient_checkpointing_cpu_offload_dtype guidance_scale
h3_activation_offload_growth_mib h3_adaln_rank h3_adapter_ema_decay h3_adapter_prompt_only h3_adapter_stats_every
h3_attention_cache_blocks h3_attn_auto_dispatch h3_attn_autotune h3_attn_vid_iso_blocks
h3_attn_vid_iso_empty_text_weight h3_attn_vid_iso_loss_mode h3_attn_vid_iso_max_tokens h3_attn_vid_iso_out_mode
h3_attn_vid_iso_qkv_out_weights h3_attn_vid_iso_weight h3_audio_loss_weight h3_audio_only_spatial_tokens
h3_audio_preservation_frames h3_audio_preservation_loss_weight h3_audio_preservation_probability
h3_base_preservation_loss_weight h3_base_preservation_probability h3_base_weights_runtime_attach h3_batched_microbatch
h3_block_sparse_block_shape h3_block_sparse_kv_fraction h3_block_sparse_start_block h3_block_sparse_threshold
h3_caption_dropout_rate h3_cfg_consistency_audio_scale h3_cfg_consistency_detach_empty
h3_cfg_consistency_empty_fm_weight h3_cfg_consistency_fm_weight h3_cfg_consistency_normalize
h3_cfg_consistency_probability h3_cfg_consistency_staged h3_cfg_consistency_target h3_cfg_consistency_video_scale
h3_cfg_consistency_weight h3_checkpoint_keep h3_compile_attention h3_convrot_int8 h3_convrot_int8_bwd
h3_convrot_int8_fused_bf16_dequant h3_convrot_int8_fwd h3_convrot_int8_lora_fused h3_dop_caption_mode
h3_dop_class_prompt h3_dop_loss_weight h3_dop_probability h3_dop_sigma_min h3_dop_trigger h3_extension_audio_latents
h3_extension_probability h3_extension_route h3_extension_video_frames h3_field_preservation_steps
h3_field_preservation_weight h3_fp8_quantization_mode h3_fp8_scaled_mm h3_frame_sigma_jitter h3_frozen_nvfp4 h3_frozen_nvfp4_compute h3_frozen_nvfp4_file
h3_fuse_frozen_teachers h3_fused_elementwise h3_fused_trainable_adaln h3_fused_indexed_adaln h3_fused_qk_norm_rope h3_fused_swiglu
h3_gradient_checkpointing_blocks h3_gradient_checkpointing_cpu_offload_pin_memory h3_gradient_checkpointing_swapped
h3_guidance_audio_scale h3_guidance_cfg_zero h3_guidance_distillation_probability h3_guidance_distillation_scale
h3_guidance_loss_form h3_guidance_loss_schedule h3_guidance_null_anchor_probability h3_guidance_null_anchor_sigma_min
h3_guidance_null_anchor_weight h3_guidance_null_anchor_weight_end h3_guidance_null_source h3_guidance_scale_range
h3_guidance_scale_sigma_max h3_guide_specs h3_image_flow_shift h3_image_timestep_sampling h3_int8_attention h3_attention_kernel
h3_keyframe_anchors h3_keyframe_random_count h3_linear_cache_blocks h3_linear_cache_dtype h3_linear_cache_max_ram_gib h3_linear_cache_mode
h3_log_step_telemetry h3_lora_fused_bf16 h3_lora_lr_multipliers h3_lora_owned_2d h3_lora_targets h3_lora_token_refiner
h3_lora_triton_up_add h3_loss_balance h3_loss_mask_normalization h3_mask_audio h3_mask_max_fraction h3_mask_min_fraction
h3_mask_mode h3_mask_probability h3_max_caption_tokens h3_measured_variance_weight_max h3_measured_variance_weighting
h3_miowtion_backend h3_miowtion_predictor h3_null_anchor_reuse_empty h3_null_anchor_shared_draws h3_nvfp4_scaled_mm h3_observed_modality
h3_overlay_training_only h3_overlay_weights h3_overlay_weights_multiplier h3_profile_steps h3_projection_scale
h3_quartet2_backward h3_quartet2_bf16_tail h3_quartet2_ffn h3_quartet2_mxfp8_tail h3_qwen_control_dropout_rate h3_reamplify_after
h3_ref_visual_token_compress_mode h3_ref_visual_token_keep_ratio h3_ref_qwen_visual_keep_ratio h3_ref_vae_visual_keep_ratio
h3_reamplify_probability h3_reamplify_scale h3_reference_route h3_reference_video_stride_rope h3_repair_caption_anchors
h3_repair_caption_probability h3_repair_null_anchor_weight h3_repair_preservation_probability h3_repair_reference
h3_repair_reference_weight h3_repair_scale h3_repair_sigma_weight h3_repair_target_multiplier
h3_reusable_activation_offload h3_rollout_field_cap h3_rollout_field_floor h3_rollout_field_floor_direction
h3_rollout_field_floor_sigma_max h3_rollout_field_floor_sigma_min h3_rollout_fused_teacher
h3_rollout_inactive_probability h3_rollout_inactive_supervision h3_rollout_inactive_weight h3_rollout_null_anchor_weight
h3_rollout_prefix h3_rollout_probability h3_rollout_steps h3_rollout_stop_min h3_rollout_stop_shifted
h3_rollout_supervision h3_rollout_teacher_config h3_rollout_teacher_magnitude_weight h3_rollout_teacher_match_dc_weight
h3_rollout_teacher_match_mag_weight h3_rollout_teacher_match_preservation_weight h3_rollout_teacher_match_sigma_max
h3_rollout_teacher_privilege h3_rollout_window h3_sample_keep_dit_resident h3_async_sample_vae_device h3_sample_vae_queue_dir h3_shift_audio h3_shift_video
h3_sigma_sqrt_max_weight h3_soar_aux_points h3_soar_rollout_steps h3_soar_weight h3_sparse_data_path
h3_sparse_exact_blocks h3_sparse_router h3_sparse_teacher_budget_offset h3_sparse_teacher_budgets
h3_sparse_teacher_eval_only h3_sparse_teacher_loss_weight h3_sparse_teacher_only h3_sparse_temporal_radius
h3_spatial_density_jitter h3_swiglu_chunk_rows h3_target_noise_coupling h3_teacher_condition_sigma_max
h3_teacher_condition_sigma_min h3_teacher_conditions h3_teacher_ema_decay h3_teacher_loss_dc_weight
h3_teacher_loss_mag_weight h3_teacher_matching h3_teacher_preservation_weight h3_term_grad_every
h3_text_encoder_blocks_to_stream h3_text_visual_max_pixels h3_text_visual_max_tokens h3_timestep_focus_max h3_timestep_focus_min
h3_timestep_focus_probability h3_token_refiner_lr_scale h3_train_sigma_bins h3_training_mode h3_two_teacher_bare_weight
h3_two_teacher_data_weight h3_two_teacher_loss_weight h3_two_teacher_multiplier h3_two_teacher_sigma_min
h3_two_teacher_snapshot_step h3_two_teacher_weights h3_validate_ema h3_validate_without_overlay
h3_validation_bare_dataset_config h3_validation_field_probe h3_validation_multipliers h3_validation_rollout_probe
h3_validation_rollout_stop h3_validation_std h3_varlen_padding h3_video_loss_weight help huggingface_path_in_repo
huggingface_repo_id huggingface_repo_type huggingface_repo_visibility huggingface_token img_in_txt_in_offloading
inductor_config int8_convrot_base learning_rate log_config log_cuda_memory_every_n_steps log_grad_metrics log_prefix
log_tracker_config log_tracker_name log_with logging_dir logit_mean logit_std lr_decay_steps lr_scheduler
lr_scheduler_args lr_scheduler_min_lr_ratio lr_scheduler_num_cycles lr_scheduler_power lr_scheduler_timescale
lr_scheduler_type lr_warmup_steps max_data_loader_n_workers max_grad_norm max_timestep max_train_epochs max_train_steps
max_validation_items metadata_arch metadata_author metadata_description metadata_license metadata_reso metadata_tags
metadata_title min_timestep mixed_precision mode_scale network_alpha network_args network_dim network_dropout
network_module network_weights no_h3_fused_indexed_adaln no_h3_fused_qk_norm_rope no_h3_fused_swiglu no_h3_nan_guard
no_metadata num_timestep_buckets nvfp4_scaled_mm one_frame optimizer_args optimizer_type output_dir output_name
persistent_data_loader_workers preserve_distribution_shape reference_image_max_pixels reference_image_short_edge
reference_image_size_mode reference_video_fps reference_video_max_pixels reference_video_short_edge resume
resume_as_new_shard resume_from_huggingface sage_attn sample_at_first sample_every_n_epochs sample_every_n_steps
sample_prompts save_and_stop_request_file save_every_n_epochs save_every_n_steps save_last_n_checkpoints save_precision
save_request_file save_state save_state_on_train_end save_state_to_huggingface scale_weight_norms sdpa seed
show_timesteps sigmoid_scale split_attn text_encoder text_encoder_quantization timestep_sampling tokenizer
training_comment use_pinned_memory_for_block_swap vae vae_dtype validate_at_start validate_every_n_epochs
validate_every_n_steps validation_dataset_config validation_max_timestep validation_min_timestep validation_seed
validation_timestep_bins wandb_api_key wandb_run_name weighting_scheme xformers
""".split()
)

DENSE_ADDITIONS = set(
    """
block_swap_trainable_ring full_bf16 h3_apollo_mini h3_quartet2_attention h3_attention_mxfp8 h3_bf16_tma_dw h3_defer_ring_writeback
h3_freeze_blocks h3_freeze_params h3_immiscible h3_multi_timestep_per_clip h3_sequential_draws h3_pack_clips h3_pack_tokens h3_block_stationary_batch h3_short_batch_swap h3_split_trainable_ring
mem_eff_save no_mem_eff_save skip_final_save
""".split()
)

LATENT_OPTIONS = set(
    """
audio_vae batch_size console_back console_num_images console_width dataset_config debug_mode device
disable_cudnn_backend faster_check faster_check_samples h3_image_frame_count h3_image_mode h3_loss_mask_pooling h3_video_vae_chunk_cache_dir help
keep_cache latent_cache_dtype num_shards num_workers one_frame reference_image_max_pixels reference_image_short_edge
reference_image_size_mode reference_video_fps reference_video_max_pixels reference_video_short_edge shard_index
skip_existing task vae vae_dtype
""".split()
)

TEXT_OPTIONS = set(
    """
batch_size cache_guidance_empty dataset_config device faster_check faster_check_samples h3_dop_caption_mode
h3_dop_class_prompt h3_dop_trigger h3_image_frame_count h3_image_mode h3_keyframe_visuals h3_max_caption_tokens
h3_nvfp4_scaled_mm h3_qwen_control_dropout h3_reference_route h3_text_encoder_blocks_to_stream h3_text_visual_max_pixels h3_text_visual_max_tokens
help keep_cache num_shards num_workers nvfp4_scaled_mm one_frame reference_image_max_pixels reference_image_short_edge
reference_image_size_mode reference_video_fps reference_video_max_pixels reference_video_short_edge shard_index
skip_existing task teacher_conditions text_encoder text_encoder_dtype text_encoder_quantization tokenizer
""".split()
)

INFERENCE_OPTIONS = set(
    """
audio-shift audio_shift audio_vae base-schedule base_schedule block_swap_granularity block_swap_h2d_only
block_swap_ring_size blocks_to_swap compile compile_auto_cache_size_limit compile_backend compile_cache_size_limit
compile_dynamic compile_fallback_to_eager compile_fullgraph compile_mode condition_image device dtype duration
first_frame first_pass_lora first_pass_scale first_pass_steps fp8_base frame_count from_file guide_audio guide_image
guide_video h3_fused_qk_norm_rope h3_image_frame_count h3_image_mode h3_learned_context h3_learned_context_composition
h3_ref_visual_token_compress_mode h3_ref_visual_token_keep_ratio h3_ref_qwen_visual_keep_ratio h3_ref_vae_visual_keep_ratio
h3_learned_context_multiplier h3_null_guidance_scale h3_nvfp4_scaled_mm h3_reference_route
h3_reference_video_stride_rope h3_select_frame h3_target_noise_coupling h3_text_encoder_blocks_to_stream
h3_text_visual_max_pixels h3_text_visual_max_tokens height help inductor_config inspect int8_convrot_base keyframe last_frame latent_upscale_scale
latent_upscaler lora_multiplier lora_weight model nvfp4_scaled_mm one_frame output prompt ratio reference_audio
reference_image reference_image_max_pixels reference_image_short_edge reference_image_size_mode reference_video
reference_video_fps reference_video_max_pixels reference_video_short_edge res-c2 res_c2 sampler sde-eta sde_eta
second_pass_strength seed steps text_encoder text_encoder_quantization tokenizer use_pinned_memory_for_block_swap vae
video-shift video_shift width
""".split()
)

TECHNIQUE_FIELDS = set(
    """
h3_base_weights_runtime_attach h3_dop_class_prompt h3_dop_loss_weight h3_dop_probability h3_dop_sigma_min h3_dop_trigger
h3_field_preservation_steps h3_field_preservation_weight h3_projection_scale h3_reamplify_after h3_reamplify_probability
h3_reamplify_scale h3_repair_caption_anchors h3_repair_caption_probability h3_repair_null_anchor_weight
h3_repair_preservation_probability h3_repair_reference h3_repair_reference_weight h3_repair_scale h3_repair_sigma_weight
h3_repair_target_multiplier h3_rollout_inactive_probability h3_rollout_inactive_supervision h3_rollout_inactive_weight
h3_rollout_teacher_match_dc_weight h3_rollout_teacher_match_mag_weight h3_rollout_teacher_match_preservation_weight
h3_rollout_teacher_match_sigma_max h3_sparse_data_path h3_sparse_exact_blocks h3_sparse_router
h3_sparse_teacher_budget_offset h3_sparse_teacher_budgets h3_sparse_teacher_eval_only h3_sparse_teacher_loss_weight
h3_sparse_teacher_only h3_sparse_temporal_radius h3_teacher_ema_decay h3_two_teacher_bare_weight
h3_two_teacher_data_weight h3_two_teacher_loss_weight h3_two_teacher_multiplier h3_two_teacher_sigma_min
h3_two_teacher_weights num_timestep_buckets preserve_distribution_shape
""".split()
)

TRAIN = "training/+page.svelte"
TECHNIQUES = "training/techniques/+page.svelte"
FFT = "training/full-finetune/H3FullFinetune.svelte"
CACHE = "caching/+page.svelte"
INFER = "inference/+page.svelte"

SHARED_VALUES = {
    "cuda_allow_tf32": True,
    "cuda_cudnn_benchmark": True,
    "disable_numpy_memmap": True,
    "ddp_timeout": 123,
    "ddp_gradient_as_bucket_view": True,
    "ddp_static_graph": True,
    "metadata_title": "Title",
    "metadata_author": "Author",
    "metadata_description": "Two words",
    "metadata_license": "MIT",
    "metadata_tags": "a,b",
    "metadata_reso": "512x512",
    "metadata_arch": "h3",
    "huggingface_repo_id": "example/model",
    "huggingface_repo_type": "model",
    "huggingface_repo_visibility": "private",
    "huggingface_path_in_repo": "weights",
    "save_state_to_huggingface": True,
    "async_upload": True,
    "resume_from_huggingface": True,
    "vae_dtype": "bfloat16",
}


@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        (create_parser, TRAIN_OPTIONS | TRAINING_CLI_ONLY),
        (dense_parser, TRAIN_OPTIONS | TRAINING_CLI_ONLY | DENSE_ADDITIONS | DENSE_CLI_ONLY),
        (latent_parser, LATENT_OPTIONS),
        (text_parser, TEXT_OPTIONS),
        (inference_parser, INFERENCE_OPTIONS),
    ],
)
def test_public_option_inventory(factory, expected):
    parser = factory()
    actual = {
        flag[2:]
        for flag, action in parser._option_string_actions.items()
        if action.help != argparse.SUPPRESS and flag.startswith("--")
    }
    assert actual == expected
    if factory in (create_parser, dense_parser):
        assert "--h3_nan_guard" not in parser._option_string_actions
        assert parser._option_string_actions["--no_h3_nan_guard"].dest == "h3_nan_guard"


def _assert_route(route, fields, section, flags=()):
    page = (Path(__file__).parents[1] / "src/musubi_tuner/gui_dashboard/frontend/src/routes" / route).read_text(encoding="utf8")
    assert fields <= type(section).model_fields.keys()
    controls = set(re.findall(r"(?<![\w-])\w+\b", page))
    switches = set(re.findall(r"--[\w-]+", page))
    assert (fields - controls) | (set(flags) - switches) == set()


def test_training_external_auth_instructions():
    page = (Path(__file__).parents[1] / "src/musubi_tuner/gui_dashboard/frontend/src/routes" / TRAIN).read_text(encoding="utf8")
    assert "wandb_api_key" not in page and "huggingface_token" not in page
    assert all(text in page for text in ("WANDB_API_KEY", "wandb login", "HF_TOKEN", "hf auth login"))


def test_training_routes():
    config = ProjectConfig()
    adapter = {a.dest for a in create_parser()._actions if a.help != argparse.SUPPRESS and a.dest.startswith("h3_")}
    cache = {"h3_text_visual_max_tokens", "h3_text_visual_max_pixels", "h3_text_encoder_blocks_to_stream", "h3_nvfp4_scaled_mm"}
    dense_only = {
        "h3_quartet2_ffn",
        "h3_quartet2_backward",
        "h3_quartet2_bf16_tail",
        "h3_quartet2_mxfp8_tail",
    }
    validation = {
        "validation_dataset_config",
        "validate_at_start",
        "validation_seed",
        "validation_timestep_bins",
        "validation_min_timestep",
        "validation_max_timestep",
        "max_validation_items",
    }
    _assert_route(
        TRAIN,
        (adapter | set(SHARED_VALUES) | validation) - cache - dense_only - TECHNIQUE_FIELDS - TRAINING_CLI_ONLY,
        config.training,
    )
    _assert_route(TECHNIQUES, TECHNIQUE_FIELDS, config.training)
    dense = set(type(config.h3_full_finetune).model_fields) - {"model_type"}
    assert dense_only | {name for name in DENSE_ADDITIONS if name.startswith("h3_")} <= dense
    _assert_route(FFT, dense, config.h3_full_finetune, H3_FFT_ADVANCED_FLAGS)


@pytest.mark.parametrize(("factories", "route"), [((latent_parser, text_parser), CACHE), ((inference_parser,), INFER)])
def test_cache_and_inference_routes(factories, route):
    config = ProjectConfig()
    section = config.caching if route == CACHE else config.inference
    aliases = {
        "vae": "h3_video_vae",
        "batch_size": "cache_batch_size",
        "steps": "sample_steps",
        "output": "output_name",
        "keyframe": "h3_keyframes",
        "condition_image": "h3_condition_images",
        "guide_image": "h3_guide_images",
        "guide_audio": "h3_guide_audios",
        "guide_video": "h3_guide_videos",
        "h3_learned_context": "h3_learned_contexts",
        "h3_learned_context_multiplier": "h3_learned_context_multipliers",
    }
    fields = set()
    actions = [action for factory in factories for action in factory()._actions]
    for action in actions:
        name = action.dest
        if name in {"help", "dataset_config"} or action.help == argparse.SUPPRESS:
            continue
        prefixed = f"h3_{name}"
        fields.add(aliases.get(name, prefixed if prefixed in type(section).model_fields else name))
    _assert_route(route, fields, section)


def _parsed(config, builder, factory):
    restored = ProjectConfig.model_validate_json(config.model_dump_json())
    cmd = builder(restored)
    script = next(i for i, value in enumerate(cmd) if value.endswith(".py") and "minimax_h3_" in value)
    return factory().parse_args(cmd[script + 1 :])


@pytest.mark.parametrize(
    ("section", "builder", "factory"),
    [("training", build_training_cmd, create_parser), ("inference", build_inference_cmd, inference_parser)],
)
def test_ref_visual_compression_round_trip(tmp_path, section, builder, factory):
    config = _config(tmp_path)
    config.training.h3_training_mode = "ref2va"
    config.inference.h3_model = "model"
    config.inference.prompt = "test"
    assert not any(arg.startswith("--h3_ref_") for arg in builder(config))
    settings = getattr(config, section)
    settings.h3_ref_visual_token_compress_mode = "drop"
    settings.h3_ref_visual_token_keep_ratio = 0.5
    settings.h3_ref_qwen_visual_keep_ratio = 1.0
    settings.h3_ref_vae_visual_keep_ratio = 0.25
    args = _parsed(config, builder, factory)
    assert args.h3_ref_visual_token_compress_mode == "drop"
    assert args.h3_ref_visual_token_keep_ratio == 0.5
    assert args.h3_ref_qwen_visual_keep_ratio == 1.0
    assert args.h3_ref_vae_visual_keep_ratio == 0.25


def test_ref_visual_compression_training_constraints(tmp_path):
    config = _config(tmp_path)
    t = config.training
    t.h3_ref_visual_token_keep_ratio = 0.5
    assert "training.h3_training_mode" in validate_training_config(config)["field_errors"]
    t.h3_training_mode = "ref2va_omni"
    assert "training.h3_training_mode" not in validate_training_config(config)["field_errors"]
    t.h3_training_mode = "ref2va"
    t.h3_sparse_router = "router.pt"
    errors = validate_training_config(config)["field_errors"]
    assert "training.h3_training_mode" not in errors
    assert "training.h3_sparse_router" in errors
    t.h3_ref_qwen_visual_keep_ratio = 1.0
    t.h3_ref_vae_visual_keep_ratio = 1.0
    assert "training.h3_sparse_router" not in validate_training_config(config)["field_errors"]


@pytest.mark.parametrize(
    "option",
    [
        "--h3_ref_visual_token_compress_mode drop",
        "--h3_ref_visual_token_keep_ratio 0.5",
        "--h3_ref_qwen_visual_keep_ratio 1",
        "--h3_ref_vae_visual_keep_ratio 1",
    ],
)
def test_dense_rejects_ref_visual_compression(option):
    with pytest.raises(ValueError, match="unsupported H3 FFT advanced flag"):
        parse_h3_fft_advanced(option)


@pytest.mark.parametrize(("guard", "expected"), [(None, None), (True, None), (False, False)])
def test_shared_training_options_and_nan_guard(tmp_path, guard, expected):
    config = _config(tmp_path)
    payload = config.model_dump()
    payload["training"]["h3_nan_guard"] = guard
    config = ProjectConfig.model_validate(payload)
    t = config.training
    t.h3_lora_triton_up_add = True
    t.huggingface_token = t.wandb_api_key = "test-sentinel"
    for name, value in SHARED_VALUES.items():
        setattr(t, name, value)
    assert "test-sentinel" not in config.model_dump_json()
    assert ProjectConfig.model_validate_json(config.model_dump_json()).training.h3_nan_guard is expected
    cmd = build_training_cmd(config)
    assert "--huggingface_token" not in cmd and "--wandb_api_key" not in cmd and "test-sentinel" not in cmd
    assert "--h3_nan_guard" not in cmd
    assert ("--no_h3_nan_guard" in cmd) == (expected is False)
    args = _parsed(config, build_training_cmd, create_parser)
    assert args.h3_nan_guard is expected and args.h3_lora_triton_up_add
    assert {name: getattr(args, name) for name in SHARED_VALUES} == SHARED_VALUES


@pytest.mark.parametrize(("pixels", "expected"), [(None, 262144), (0, 0), (4096, 4096)])
@pytest.mark.parametrize(("mult", "values"), [(0.5, [0.5, 1.0]), ([0.25, 0.75], [0.25, 0.75]), ([], [1.0, 1.0])])
def test_inference_overrides(tmp_path, pixels, expected, mult, values):
    config = _config(tmp_path)
    config.caching.h3_text_visual_max_pixels = 262144
    i = config.inference
    i.h3_model = "model"
    i.prompt = "test"
    config.caching.h3_text_visual_max_tokens = 256
    i.h3_text_visual_max_tokens = None if pixels is None else pixels // 16
    i.h3_text_visual_max_pixels = pixels
    i.lora_weight = '"one adapter" two'
    i.lora_multiplier = mult
    args = _parsed(config, build_inference_cmd, inference_parser)
    assert args.h3_text_visual_max_tokens == (256 if pixels is None else pixels // 16)
    assert args.h3_text_visual_max_pixels == expected
    assert args.lora_weight == [Path("one adapter"), Path("two")] and args.lora_multiplier == values


@pytest.mark.parametrize(("multiplier", "expected"), [([0.8, 0.5], "0.8"), ([0.0], "0.0"), ([], "1.0"), (0.25, "0.25")])
def test_ltx2_multiplier_after_h3_switch(tmp_path, monkeypatch, multiplier, expected):
    monkeypatch.setattr("musubi_tuner.gui_dashboard.command_builder._find_script", lambda name: name)
    config = _config(tmp_path)
    config.inference.lora_weight = "one.pt two.pt"
    config.inference.lora_multiplier = multiplier
    config.inference.model_type = "ltx2"
    cmd = build_inference_cmd(config)
    assert cmd[cmd.index("--lora_multiplier") + 1] == expected
    assert config.inference.lora_multiplier == multiplier


@pytest.mark.parametrize(
    ("field", "validate", "extra"),
    [
        ("caching.cache_latents_extra_args", validate_cache_latents_config, "--huggingface_t=test-sentinel"),
        ("caching.cache_text_extra_args", validate_cache_text_config, '"--hf_token" test-sentinel'),
        ("training.extra_args", validate_training_config, "--wandb_a test-sentinel"),
        ("full_finetune.extra_args", validate_full_finetune_config, "--huggingface_token test-sentinel"),
    ],
)
def test_credential_preflight(tmp_path, field, validate, extra):
    config = _config(tmp_path)
    config.training.model_type = "ltx2"
    section, name = field.split(".")
    setattr(getattr(config, section), name, extra)
    report = validate(config)
    assert any("external authentication" in message for message in report["field_errors"][field])
    assert "test-sentinel" not in str(report)


@pytest.mark.parametrize("extra", ['--task "unclosed', "--h3_text_visual_max_pixels notanint"])
def test_invalid_cache_overrides_do_not_block_consumers(tmp_path, extra):
    config = _config(tmp_path)
    config.caching.h3_text_visual_max_pixels = 4096
    config.caching.cache_text_extra_args = extra
    config.inference.h3_model = "model"
    config.inference.prompt = "test"
    assert "caching.cache_text_extra_args" in validate_cache_text_config(config)["field_errors"]
    assert _parsed(config, build_inference_cmd, inference_parser).h3_text_visual_max_pixels == 4096
    assert _parsed(config, build_training_cmd, create_parser).h3_text_visual_max_pixels == 4096


def test_cache_inherited_options_and_identity(tmp_path):
    config = _config(tmp_path)
    c = config.caching
    c.faster_check = True
    c.faster_check_samples = 13
    c.h3_text_visual_max_pixels = 123
    c.h3_text_visual_max_tokens = 42
    c.cache_text_extra_args = "--h3_text_visual_max_pixels 2048 --h3_text_visual_max_tokens 128"
    values = dict(debug_mode="console", console_back="BLUE", console_num_images=3, console_width=100, disable_cudnn_backend=True)
    for k, v in values.items():
        setattr(c, k, v)
    latent = _parsed(config, build_cache_latents_cmd, latent_parser)
    text = _parsed(config, build_cache_text_cmd, text_parser)
    assert latent.faster_check_samples == text.faster_check_samples == 13
    assert {k: getattr(latent, k) for k in values} == values
    assert text.h3_text_visual_max_tokens == _parsed(config, build_training_cmd, create_parser).h3_text_visual_max_tokens == 128
    assert text.h3_text_visual_max_pixels == _parsed(config, build_training_cmd, create_parser).h3_text_visual_max_pixels == 2048


def test_h3_adapter_controls_round_trip(tmp_path: Path) -> None:
    config = _config(tmp_path)
    t = config.training
    t.blocks_to_swap = 38
    t.block_swap_h2d_only = t.use_pinned_memory_for_block_swap = True
    t.block_swap_pin_pool_blocks = 3
    t.h3_cfg_consistency_weight = 0.3
    t.h3_cfg_consistency_probability = 0.7
    t.h3_cfg_consistency_video_scale = "1,2"
    t.h3_cfg_consistency_audio_scale = "1,3"
    t.h3_cfg_consistency_staged = True
    config.caching.h3_cache_guidance_empty = True
    parser = create_parser()
    for network in ("algo=loha", "algo=lokr factor=4", "nora=forward loraplus_lr_ratio=2", "sds=True"):
        t.network_args = network
        restored = ProjectConfig.model_validate_json(config.model_dump_json())
        cmd = build_training_cmd(restored)
        index = next(i for i, value in enumerate(cmd) if value.endswith("minimax_h3_train_network.py"))
        args = parser.parse_args(cmd[index + 1 :])
        assert args.network_args == network.split()
        assert args.block_swap_pin_pool_blocks == 3
        assert args.h3_cfg_consistency_staged
        assert args.h3_cfg_consistency_weight == 0.3 and args.h3_cfg_consistency_probability == 0.7
        assert args.h3_cfg_consistency_video_scale == "1,2" and args.h3_cfg_consistency_audio_scale == "1,3"
        assert not any("cfg_consistency" in key or "pin_pool" in key for key in validate_training_config(restored)["field_errors"])


def test_h3_velocity_and_attention_controls_round_trip(tmp_path: Path) -> None:
    config = _config(tmp_path)
    values = {
        "h3_cfg_consistency_weight": 0.3,
        "h3_cfg_consistency_target": "velocity",
        "h3_cfg_consistency_normalize": "none",
        "h3_cfg_consistency_fm_weight": 0.0,
        "h3_cfg_consistency_detach_empty": True,
        "h3_attn_vid_iso_weight": 0.2,
        "h3_attn_vid_iso_qkv_out_weights": "1,2,3,4",
        "h3_attn_vid_iso_blocks": "1:3",
        "h3_attn_vid_iso_max_tokens": 128,
        "h3_attn_vid_iso_out_mode": "all",
        "h3_attn_vid_iso_loss_mode": "rms",
        "h3_attn_vid_iso_empty_text_weight": 0.5,
    }
    for field, value in values.items():
        setattr(config.training, field, value)
    cmd = build_training_cmd(ProjectConfig.model_validate_json(config.model_dump_json()))
    index = next(i for i, value in enumerate(cmd) if value.endswith("minimax_h3_train_network.py"))
    args = create_parser().parse_args(cmd[index + 1 :])
    assert {field: getattr(args, field) for field in values} == values


def test_h3_cfg_merged_weights_and_empty_fm_requirements(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.caching.h3_cache_guidance_empty = True
    t = config.training
    t.base_weights = "base.safetensors"
    t.h3_cfg_consistency_weight = 0.3
    t.h3_cfg_consistency_empty_fm_weight = 0.2
    empty = "training.h3_cfg_consistency_empty_fm_weight"
    errors = validate_training_config(config)["field_errors"]
    assert "training.h3_cfg_consistency_weight" in errors and empty in errors
    t.h3_cfg_consistency_target = "velocity"
    errors = validate_training_config(config)["field_errors"]
    assert "training.h3_cfg_consistency_weight" not in errors and empty not in errors
    t.h3_cfg_consistency_detach_empty = True
    assert empty in validate_training_config(config)["field_errors"]
    t.h3_cfg_consistency_detach_empty = False
    t.h3_cfg_consistency_weight = 0.0
    assert empty in validate_training_config(config)["field_errors"]
    for invalid in (-0.1, float("inf"), float("nan")):
        t.h3_cfg_consistency_fm_weight = t.h3_cfg_consistency_empty_fm_weight = invalid
        errors = validate_training_config(config)["field_errors"]
        assert "training.h3_cfg_consistency_fm_weight" in errors and empty in errors


def test_h3_consistency_and_pool_requirements(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.training.block_swap_pin_pool_blocks = 2
    config.training.h3_cfg_consistency_weight = 0.2
    config.training.h3_cfg_consistency_probability = 0
    config.training.h3_cfg_consistency_video_scale = "0.5"
    errors = validate_training_config(config)["field_errors"]
    assert "training.block_swap_pin_pool_blocks" in errors
    assert "training.h3_cfg_consistency_weight" in errors
    assert "training.h3_cfg_consistency_probability" in errors
    assert "training.h3_cfg_consistency_video_scale" in errors


@pytest.mark.parametrize("network", ["sds=True", "algo=lokr factor=4", "algo=loha"])
def test_triton_requires_standard_lora(tmp_path, network):
    config = _config(tmp_path)
    config.training.network_args = network
    config.training.h3_lora_triton_up_add = True
    assert "training.h3_lora_triton_up_add" in validate_training_config(config)["field_errors"]


@pytest.mark.parametrize(
    ("scale", "toggle", "targets", "multipliers", "field"),
    [
        (2, False, None, "", "h3_token_refiner_lr_scale"),
        (0, True, None, "", "h3_token_refiner_lr_scale"),
        (float("nan"), True, None, "", "h3_token_refiner_lr_scale"),
        (float("inf"), True, None, "", "h3_token_refiner_lr_scale"),
        (2, True, None, "", None),
        (2, False, "attention;token_refiner", "", None),
        (2, True, None, "abc=0.5", "h3_lora_lr_multipliers"),
        (1, False, None, "abc=0.5", None),
        (1, False, None, "[=1", "h3_lora_lr_multipliers"),
        (1, False, None, "abc=nan", "h3_lora_lr_multipliers"),
        (1, False, None, "abc=inf", "h3_lora_lr_multipliers"),
        (1, False, None, "abc=0", "h3_lora_lr_multipliers"),
    ],
)
def test_adapter_lr_rules(tmp_path, scale, toggle, targets, multipliers, field):
    config = _config(tmp_path)
    t = config.training
    t.h3_token_refiner_lr_scale = scale
    t.h3_lora_token_refiner = toggle
    t.h3_lora_targets = targets
    t.h3_lora_lr_multipliers = multipliers
    errors = validate_training_config(config)["field_errors"]
    if field:
        assert f"training.{field}" in errors
    else:
        assert (
            not {
                "training.h3_token_refiner_lr_scale",
                "training.h3_lora_lr_multipliers",
                "training.h3_lora_targets",
                "training.extra_args",
            }
            & errors.keys()
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"gradient_checkpointing": False},
        {"gradient_checkpointing_cpu_offload": True},
        {"h3_checkpoint_keep": "attention"},
        {"compile": True, "compile_fullgraph": True},
        {"flash_attn": True},
        {"h3_int8_attention": "train"},
        {"h3_attn_autotune": True},
        {"h3_block_sparse_kv_fraction": 0.2},
        {"h3_block_sparse_threshold": 0.1},
        {"h3_sparse_router": "router.pt"},
        {"h3_miowtion_predictor": "predictor.pt"},
        {"extra_args": "--h3_attention_cache_blocks 51"},
    ],
)
def test_adapter_attention_cache(tmp_path, settings):
    config = _config(tmp_path)
    t = config.training
    t.gradient_checkpointing = True
    t.h3_attention_cache_blocks = 50
    key = "training.h3_attention_cache_blocks"
    assert key not in validate_training_config(config)["field_errors"]
    for name, value in settings.items():
        setattr(t, name, value)
    assert key in validate_training_config(config)["field_errors"]


@pytest.mark.parametrize("value", [-1, 51])
def test_attention_cache_schema_bounds(value):
    with pytest.raises(ValueError):
        ProjectConfig(training={"h3_attention_cache_blocks": value})


@pytest.mark.parametrize(
    ("settings", "error_field"),
    [
        ({"gradient_checkpointing": False}, "h3_linear_cache_blocks"),
        ({"gradient_checkpointing_cpu_offload": True}, "h3_linear_cache_blocks"),
        ({"h3_checkpoint_keep": "attention"}, "h3_linear_cache_blocks"),
        ({"compile": True, "compile_fullgraph": True}, "h3_linear_cache_blocks"),
        ({"h3_swiglu_chunk_rows": 64}, "h3_linear_cache_blocks"),
        ({"fp8_base": True}, "h3_linear_cache_blocks"),
        ({"int8_convrot_base": True}, "h3_linear_cache_blocks"),
        ({"h3_convrot_int8": True}, "h3_linear_cache_blocks"),
        ({"h3_lora_fused_bf16": True}, "h3_linear_cache_blocks"),
        ({"extra_args": "--h3_linear_cache_blocks 51"}, "h3_linear_cache_blocks"),
        ({"h3_linear_cache_blocks": 0, "h3_linear_cache_max_ram_gib": 1.0}, "h3_linear_cache_max_ram_gib"),
    ],
)
def test_adapter_linear_cache(tmp_path, settings, error_field):
    config = _config(tmp_path)
    t = config.training
    t.gradient_checkpointing = True
    t.h3_frozen_nvfp4 = True
    t.h3_linear_cache_blocks = 50
    t.h3_linear_cache_mode = "all"
    t.h3_linear_cache_max_ram_gib = 8.0
    assert "training.h3_linear_cache_blocks" not in validate_training_config(config)["field_errors"]
    assert "training.h3_linear_cache_max_ram_gib" not in validate_training_config(config)["field_errors"]
    for name, value in settings.items():
        setattr(t, name, value)
    assert f"training.{error_field}" in validate_training_config(config)["field_errors"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("h3_linear_cache_blocks", -1),
        ("h3_linear_cache_blocks", 51),
        ("h3_linear_cache_mode", "invalid"),
        ("h3_linear_cache_dtype", "fp16"),
        ("h3_linear_cache_max_ram_gib", -1.0),
        ("h3_linear_cache_max_ram_gib", float("inf")),
        ("h3_linear_cache_max_ram_gib", float("nan")),
        ("h3_frozen_nvfp4_compute", "invalid"),
    ],
)
def test_nvfp4_compute_and_linear_cache_schema_bounds(field, value):
    with pytest.raises(ValueError):
        ProjectConfig(training={field: value})


@pytest.mark.parametrize(
    ("trigger", "prompt", "mode"), [("a", "", "class"), ("", "b", "class"), ("", "", "bare"), ("a", "b", "bare")]
)
def test_raw_dop_fields(tmp_path, trigger, prompt, mode):
    config = _config(tmp_path)
    c = config.caching
    c.h3_dop_trigger = trigger
    c.h3_dop_class_prompt = prompt
    c.h3_dop_caption_mode = mode
    assert "caching.h3_dop_caption_mode" in validate_cache_text_config(config)["field_errors"]


def test_keyframes_require_effective_t2va(tmp_path):
    config = _config(tmp_path)
    c = config.caching
    c.h3_keyframe_visuals = "first,last"
    c.h3_task = "fl2va"
    assert "caching.h3_keyframe_visuals" in validate_cache_text_config(config)["field_errors"]
    c.cache_text_extra_args = "--task t2va"
    assert "caching.h3_keyframe_visuals" not in validate_cache_text_config(config)["field_errors"]


@pytest.mark.parametrize(
    "extra", ["--huggingface_token test-sentinel", "--huggingface_t=test-sentinel", "--wandb_api_key test-sentinel"]
)
def test_training_rejects_credentials_in_raw_options(tmp_path, extra):
    config = _config(tmp_path)
    config.training.extra_args = extra
    with pytest.raises(ValueError, match="external authentication") as exc:
        build_training_cmd(config)
    assert "test-sentinel" not in str(exc.value)


def test_sample_worker_options(tmp_path: Path):
    config = _config(tmp_path)
    t = config.training
    assert "--h3_async_sample_vae_device" not in build_training_cmd(config)
    t.h3_async_sample_vae_device = "cuda:1"
    command = build_training_cmd(config)
    assert command[command.index("--h3_async_sample_vae_device") + 1] == "cuda:1"
    t.h3_sample_vae_queue_dir = "shared jobs"
    assert "training.h3_async_sample_vae_device" in validate_training_config(config)["field_errors"]
    t.h3_async_sample_vae_device = ""
    t.sample_prompts = "prompts.txt"
    config.caching.h3_audio_vae = config.caching.h3_video_vae = ""
    config.caching.h3_text_encoder = "text"
    command = build_training_cmd(config)
    assert command[command.index("--h3_sample_vae_queue_dir") + 1] == "shared jobs"
    assert "--vae" not in command and "--audio_vae" not in command
    assert "caching.h3_video_vae" not in validate_training_config(config)["field_errors"]


def test_speed_controls_and_help_follow_training_parsers():
    from musubi_tuner.gui_dashboard.h3_flag_registry import get_h3_metadata

    flags = {(item["surface"], item["field"]): item for item in get_h3_metadata()["flags"]}
    for surface, parser in (("training", create_parser()), ("full_finetune", dense_parser())):
        assert flags[surface, "h3_linear_cache_dtype"]["section"] == "memory"
        assert "H3_FP8_ATTN_NATIVE_BWD=0" in flags[surface, "h3_attention_kernel"]["hint"]
        assert "H3_FP8_ATTN_NATIVE_BWD=0" in parser.format_help()
        assert ((surface, "h3_quartet2_attention") in flags) == (surface == "full_finetune")
    for route in (TRAIN, FFT):
        page = (Path(__file__).parents[1] / "src/musubi_tuner/gui_dashboard/frontend/src/routes" / route).read_text("utf8")
        assert "t.h3_attention_kernel === 'sm120_fp8'" in page
        assert "degrades convergence" in page and "sm120_fp8_hadamard" in page
