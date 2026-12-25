from pathlib import Path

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


def test_public_h3_training_options_have_dashboard_fields() -> None:
    import argparse

    from musubi_tuner.minimax_h3_train import create_parser as dense_parser

    def flags(parser):
        return {a.dest for a in parser._actions if a.help != argparse.SUPPRESS and a.dest.startswith("h3_")}

    project = ProjectConfig()
    adapter = flags(create_parser())
    dense = flags(dense_parser())
    # The adapter parser also registers the dense-only Quartet options.
    shared_cache = {"h3_text_visual_max_pixels", "h3_text_encoder_blocks_to_stream", "h3_nvfp4_scaled_mm"}
    dense_only = {"h3_quartet2_ffn", "h3_quartet2_backward", "h3_quartet2_bf16_tail"}
    assert not adapter - shared_cache - dense_only - type(project.training).model_fields.keys()
    assert shared_cache <= type(project.caching).model_fields.keys()
    cli_only = {
        "h3_freeze_blocks",
        "h3_freeze_params",
        "h3_token_refiner_lr_scale",
        "h3_lora_lr_multipliers",
        "h3_log_step_telemetry",
        "h3_nan_guard",
    }
    assert not ((dense - adapter) | dense_only) - cli_only - type(project.h3_full_finetune).model_fields.keys()

    dashboard = Path(__file__).resolve().parents[1] / "src/musubi_tuner/gui_dashboard"
    frontend = " ".join(
        path.read_text(encoding="utf-8")
        for path in (dashboard / "frontend/src").rglob("*")
        if path.suffix in {".js", ".svelte"} and ".test." not in path.name
    )
    builder = (dashboard / "command_builder.py").read_text(encoding="utf-8")
    expected = (adapter | dense) - cli_only
    assert not {field for field in expected if field not in frontend}
    assert not {field for field in expected if field not in builder}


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
