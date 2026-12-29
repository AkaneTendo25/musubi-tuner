from pathlib import Path

import pytest

from musubi_tuner.gui_dashboard.command_builder import build_full_finetune_cmd
from musubi_tuner.gui_dashboard.h3_fft_advanced import H3_FFT_ADVANCED_FLAGS, parse_h3_fft_advanced
from musubi_tuner.gui_dashboard.project_schema import DatasetEntry, ProjectConfig
from musubi_tuner.gui_dashboard.validation import validate_full_finetune_config, validate_process_config
from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer, create_parser


def _config(tmp_path: Path) -> ProjectConfig:
    config = ProjectConfig(project_dir=str(tmp_path))
    config.full_finetune.backend = "minimax_h3"
    config.h3_full_finetune.h3_model = "h3.safetensors"
    config.h3_full_finetune.output_dir = "output"
    config.dataset.datasets = [DatasetEntry(type="video", directory="train", target_frames=22)]
    return config


def _args(config):
    command = build_full_finetune_cmd(config)
    index = next(i for i, value in enumerate(command) if value.endswith("minimax_h3_train.py"))
    return create_parser().parse_args(command[index + 1 :])


def _preflight(args):
    trainer = MiniMaxH3Trainer()
    trainer._validate_full_finetune_args(args)
    trainer.handle_model_specific_args(args)


def test_allowlisted_actions_exist_in_fft_parser():
    parser = create_parser()
    for flag in H3_FFT_ADVANCED_FLAGS:
        assert flag in parser._option_string_actions
    assert len(set(H3_FFT_ADVANCED_FLAGS)) == len(H3_FFT_ADVANCED_FLAGS)


@pytest.mark.parametrize(
    "raw",
    [
        "--dataset_config other.toml",
        "--datas other.toml",
        "--config_file other.toml",
        "--optimizer_type AdamW",
        "--network_module unsafe",
        "--network_args x=y",
        "--h3_freeze_blocks 0-49",
        "--h3_sparse_router x",
        "--h3_fc2_cache_blocks 1",
        "--h3_soar_weight 0.1",
        "--full_fp16",
        "--h3_training_mode ref2va",
        "--h3_qwen_control_dropout_rate 0.2",
        "--h3_reference_r qwen_image_only",
        "--h3_video_loss_weight 1 --dataset_config other.toml",
        "--",
    ],
)
def test_non_allowlisted_options_cannot_be_built_or_launched(tmp_path, raw):
    config = _config(tmp_path)
    config.h3_full_finetune.h3_advanced_options = raw
    with pytest.raises(ValueError):
        build_full_finetune_cmd(config)
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]
    assert not validate_process_config("full_finetune", config)["ok"]


def test_relevant_conditioning_and_cache_identity_roundtrip(tmp_path):
    config = _config(tmp_path)
    config.caching.h3_task = "ref2va"
    config.caching.h3_reference_route = "qwen_image_only"
    config.caching.h3_reference_video_fps = 2
    config.caching.h3_max_caption_tokens = 128
    config.caching.h3_text_visual_max_pixels = 65536
    t = config.h3_full_finetune
    t.h3_training_mode = "ref2va"
    t.h3_advanced_options = (
        "--h3_reference_route qwen_image_only --h3_reference_video_stride_rope "
        "--h3_max_caption_tokens 128 --h3_text_visual_max_pixels 65536 "
        "--h3_image_timestep_sampling uniform --h3_shift_video 10 --h3_shift_audio 2 "
        "--h3_video_loss_weight 0.75 --h3_audio_loss_weight 0.25 --h3_loss_mask_normalization full "
        "--h3_mask_mode box --h3_mask_probability 0.5"
    )
    project = tmp_path / "project.json"
    config.save(project)
    restored = ProjectConfig.load(project)
    assert restored.h3_full_finetune.h3_advanced_options == t.h3_advanced_options
    args = _args(restored)
    assert args.h3_reference_route == "qwen_image_only" and args.h3_reference_video_stride_rope
    assert (args.h3_max_caption_tokens, args.h3_text_visual_max_pixels, args.reference_video_fps) == (128, 65536, 2)
    assert (args.h3_video_loss_weight, args.h3_audio_loss_weight, args.h3_mask_mode) == (0.75, 0.25, "box")
    _preflight(args)
    assert validate_full_finetune_config(restored)["ok"]


def test_cache_trailing_values_are_checked_with_real_parser(tmp_path):
    config = _config(tmp_path)
    c, t = config.caching, config.h3_full_finetune
    c.h3_task = "t2va"
    c.cache_text_extra_args = "--ta ref2va --h3_r text_only --h3_max_caption_tokens 64 --h3_text_visual_max_pixels 2048"
    t.h3_training_mode = "ref2va"
    t.h3_advanced_options = "--h3_reference_route text_only --h3_max_caption_tokens 64 --h3_text_visual_max_pixels 2048"
    assert validate_full_finetune_config(config)["ok"]
    args = _args(config)
    assert (args.h3_reference_route, args.h3_max_caption_tokens, args.h3_text_visual_max_pixels) == ("text_only", 64, 2048)
    _preflight(args)
    t.h3_advanced_options = "--h3_reference_route text_only"
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]
    t.dataset_config = "external.toml"
    assert "h3_full_finetune.h3_advanced_options" not in validate_full_finetune_config(config)["field_errors"]


def test_caption_dropout_requires_matching_shared_text_cache(tmp_path):
    config = _config(tmp_path)
    t, c = config.h3_full_finetune, config.caching
    t.h3_advanced_options = "--h3_caption_dropout_rate 0.1"
    report = validate_full_finetune_config(config)
    messages = report["field_errors"]["h3_full_finetune.h3_advanced_options"]
    assert any("Caption dropout" in message for message in messages)
    c.cache_text_extra_args = "--cache_guidance_empty"
    assert validate_full_finetune_config(config)["ok"]
    c.cache_text_extra_args = ""
    t.dataset_config = "external.toml"
    assert "h3_full_finetune.h3_advanced_options" not in validate_full_finetune_config(config)["field_errors"]


def test_external_training_with_shared_validation_checks_cache_task(tmp_path):
    config = _config(tmp_path)
    config.h3_full_finetune.dataset_config = "external.toml"
    config.h3_full_finetune.h3_training_mode = "ref2va"
    config.h3_full_finetune.validate_at_start = True
    config.dataset.validation_datasets = [DatasetEntry(type="video", directory="validation", target_frames=22)]
    assert "caching.h3_task" in validate_full_finetune_config(config)["field_errors"]
    config.caching.cache_text_extra_args = "--ta ref2va"
    assert "caching.h3_task" not in validate_full_finetune_config(config)["field_errors"]


def test_cache_dataset_override_does_not_bind_external_cache_to_gui_rows(tmp_path):
    config = _config(tmp_path)
    config.caching.cache_text_extra_args = "--dataset_con external.toml --task ref2va --h3_reference_route text_only"
    config.h3_full_finetune.h3_advanced_options = "--h3_shift_video 10"
    report = validate_full_finetune_config(config)
    assert "caching.h3_task" not in report["field_errors"]
    assert "h3_full_finetune.h3_advanced_options" not in report["field_errors"]


def test_preflight_does_not_export_whitespace_dataset_config(tmp_path, monkeypatch):
    config = _config(tmp_path)
    config.h3_full_finetune.dataset_config = "  "
    config.h3_full_finetune.h3_advanced_options = "--h3_shift_video 10"
    monkeypatch.setattr(
        "musubi_tuner.gui_dashboard.command_builder.export_h3_training_dataset_toml",
        lambda *args, **kwargs: pytest.fail("validation wrote a dataset TOML"),
    )
    assert validate_full_finetune_config(config)["ok"]


def test_checkpoint_offload_rank_and_compile_preflight(tmp_path):
    config = _config(tmp_path)
    t = config.h3_full_finetune
    t.h3_advanced_options = (
        "--h3_gradient_checkpointing_blocks 50 --gradient_checkpointing_cpu_offload "
        "--h3_gradient_checkpointing_cpu_offload_pin_memory --h3_reusable_activation_offload "
        "--h3_activation_offload_growth_mib 4 --gradient_checkpointing_cpu_offload_dtype fp8_e4m3 --h3_adaln_rank 16"
    )
    args = _args(config)
    assert args.gradient_checkpointing_cpu_offload and args.h3_reusable_activation_offload
    assert args.h3_activation_offload_growth_mib == 4 and args.h3_adaln_rank == 16
    _preflight(args)
    assert validate_full_finetune_config(config)["ok"]
    t.h3_advanced_options = "--compile --compile_mode max-autotune-no-cudagraphs --h3_compile_attention inline --h3_fused_swiglu"
    args = _args(config)
    assert args.compile and args.h3_fused_swiglu
    _preflight(args)
    assert validate_full_finetune_config(config)["ok"]


def test_field_probe_and_profiler_preflight(tmp_path):
    config = _config(tmp_path)
    t = config.h3_full_finetune
    config.dataset.validation_datasets = [DatasetEntry(type="video", directory="validation", target_frames=22)]
    config.caching.h3_cache_guidance_empty = True
    t.validate_at_start = True
    t.h3_advanced_options = "--h3_validation_field_probe --h3_validation_std --h3_profile_steps 1 --h3_sample_keep_dit_resident"
    args = _args(config)
    assert args.h3_validation_field_probe and args.h3_validation_std and args.h3_profile_steps == 1
    _preflight(args)
    assert validate_full_finetune_config(config)["ok"]
    t.validate_at_start = False
    t.validate_every_n_steps = 10
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]
    t.resume = "state"
    assert "h3_full_finetune.h3_advanced_options" not in validate_full_finetune_config(config)["field_errors"]


@pytest.mark.parametrize(
    "raw",
    [
        "--h3_video_loss_weight nan",
        "--h3_mask_probability 2",
        "--h3_gradient_checkpointing_blocks 51",
        "--h3_gradient_checkpointing_swapped",
        "--h3_reusable_activation_offload",
        "--h3_adaln_rank 0",
        "--resume_as_new_shard",
        "--h3_reference_video_stride_rope",
        "--h3_target_noise_coupling shared",
        "--h3_attn_autotune --h3_attn_auto_dispatch",
        "--compile --h3_compile_attention opaque --compile_fullgraph",
    ],
)
def test_invalid_advanced_combinations_fail_before_launch(tmp_path, raw):
    config = _config(tmp_path)
    config.h3_full_finetune.h3_advanced_options = raw
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]
    assert not validate_process_config("full_finetune", config)["ok"]


def test_shared_target_noise_requires_one_frame_slots(tmp_path):
    config = _config(tmp_path)
    config.dataset.datasets = [DatasetEntry(type="image", directory="train", multiple_target=True, fp_1f_target_indices=[-1, 1])]
    config.h3_full_finetune.h3_one_frame = True
    config.h3_full_finetune.h3_advanced_options = "--h3_target_noise_coupling shared"
    args = _args(config)
    assert args.one_frame and args.h3_target_noise_coupling == "shared"
    _preflight(args)
    assert validate_full_finetune_config(config)["ok"]


def test_gui_dataset_masks_and_modality_weights(tmp_path):
    config = _config(tmp_path)
    row, t = config.dataset.datasets[0], config.h3_full_finetune
    row.h3_target_modalities = "video"
    t.h3_advanced_options = "--h3_video_loss_weight 0"
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]
    t.h3_advanced_options = "--h3_mask_mode dataset"
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]
    row.conditioning_mask_directory = "masks"
    assert validate_full_finetune_config(config)["ok"]
    t.h3_advanced_options = ""
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]
    row.conditioning_mask_directory = ""
    row.directory = ""
    row.jsonl_file = "records.jsonl"
    t.h3_advanced_options = "--h3_mask_mode dataset"
    assert "h3_full_finetune.h3_advanced_options" not in validate_full_finetune_config(config)["field_errors"]


def test_resume_as_new_shard_uses_explicit_resume(tmp_path):
    config = _config(tmp_path)
    config.h3_full_finetune.resume = "saved-state"
    config.h3_full_finetune.h3_advanced_options = "--resume_as_new_shard"
    args = _args(config)
    assert args.resume == "saved-state" and args.resume_as_new_shard
    _preflight(args)
    assert validate_full_finetune_config(config)["ok"]


def test_old_projects_and_ltx_remain_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr("musubi_tuner.gui_dashboard.command_builder._find_script", lambda name: name)
    old = ProjectConfig(project_dir=str(tmp_path)).model_dump()
    old["h3_full_finetune"].pop("h3_advanced_options")
    config = ProjectConfig.model_validate(old)
    assert config.h3_full_finetune.h3_advanced_options == ""
    before = build_full_finetune_cmd(config)
    config.h3_full_finetune.h3_advanced_options = "--h3_sparse_router unsupported"
    assert build_full_finetune_cmd(config) == before
    assert parse_h3_fft_advanced("") == ([], {})


def test_dense_typed_controls_round_trip(tmp_path):
    config = _config(tmp_path)
    t = config.h3_full_finetune
    t.h3_linear_cache_blocks = 50
    t.h3_linear_cache_dtype = "fp8"
    t.h3_linear_cache_mode = "fc1"
    t.h3_linear_cache_max_ram_gib = 2.5
    t.h3_bf16_tma_dw = True
    t.h3_freeze_blocks = "0-2,49"
    t.h3_freeze_params = "blocks\\.\\d{1,2}\n\nx y"
    args = _args(ProjectConfig.model_validate_json(config.model_dump_json()))
    assert args.gradient_checkpointing and args.sdpa
    assert args.h3_linear_cache_dtype == "fp8"
    assert (args.h3_linear_cache_blocks, args.h3_linear_cache_mode, args.h3_linear_cache_max_ram_gib) == (50, "fc1", 2.5)
    assert args.h3_bf16_tma_dw and args.h3_freeze_blocks == "0-2,49"
    assert args.h3_freeze_params == [r"blocks\.\d{1,2}", "x y"]
    assert validate_full_finetune_config(config)["ok"]


@pytest.mark.parametrize("enabled", [True, False])
def test_shared_fft_switches_round_trip(tmp_path, enabled):
    config = _config(tmp_path)
    prefix = "--" if enabled else "--no_"
    raw = (
        "--h3_train_sigma_bins --h3_log_step_telemetry --no_h3_nan_guard --h3_batched_microbatch "
        "--h3_timestep_focus_min 0.1 --h3_timestep_focus_max 0.8 --h3_timestep_focus_probability 0.4 "
        f"{prefix}h3_fused_qk_norm_rope {prefix}h3_fused_indexed_adaln --h3_fused_elementwise "
        "--h3_measured_variance_weighting curve.json --h3_measured_variance_weight_max 3"
    )
    config.h3_full_finetune.h3_advanced_options = raw
    args = _args(config)
    assert args.h3_train_sigma_bins and args.h3_log_step_telemetry and args.h3_nan_guard is False
    assert args.h3_batched_microbatch and args.h3_fused_elementwise
    assert (args.h3_timestep_focus_min, args.h3_timestep_focus_max, args.h3_timestep_focus_probability) == (0.1, 0.8, 0.4)
    assert args.h3_fused_qk_norm_rope is enabled and args.h3_fused_indexed_adaln is enabled
    assert (args.h3_measured_variance_weighting, args.h3_measured_variance_weight_max) == ("curve.json", 3)
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("h3_linear_cache_blocks", -1),
        ("h3_linear_cache_blocks", 51),
        ("h3_linear_cache_mode", "invalid"),
        ("h3_linear_cache_dtype", "fp16"),
        ("h3_linear_cache_max_ram_gib", -1),
        ("h3_linear_cache_max_ram_gib", float("inf")),
        ("h3_linear_cache_max_ram_gib", float("nan")),
    ],
)
def test_linear_cache_schema_limits(field, value):
    with pytest.raises(ValueError):
        ProjectConfig(h3_full_finetune={field: value})


@pytest.mark.parametrize(
    ("settings", "field"),
    [
        ({"h3_linear_cache_blocks": 0, "h3_linear_cache_dtype": "fp8"}, "h3_linear_cache_dtype"),
        ({"h3_linear_cache_blocks": 0, "h3_linear_cache_max_ram_gib": 1}, "h3_linear_cache_max_ram_gib"),
        ({"h3_advanced_options": "--gradient_checkpointing_cpu_offload"}, "h3_linear_cache_blocks"),
        ({"h3_checkpoint_keep": "attention"}, "h3_linear_cache_blocks"),
        ({"h3_advanced_options": "--compile_fullgraph"}, "h3_linear_cache_blocks"),
        ({"h3_advanced_options": "--h3_swiglu_chunk_rows 64"}, "h3_linear_cache_blocks"),
        ({"h3_quartet2_ffn": True}, "h3_linear_cache_blocks"),
        ({"h3_attention_mxfp8": "forward"}, "h3_linear_cache_mode"),
    ],
)
def test_linear_cache_conflicts(tmp_path, settings, field):
    config = _config(tmp_path)
    t = config.h3_full_finetune
    t.h3_linear_cache_blocks = 3
    for name, value in settings.items():
        setattr(t, name, value)
    assert f"h3_full_finetune.{field}" in validate_full_finetune_config(config)["field_errors"]


@pytest.mark.parametrize(
    "settings",
    [
        {"h3_checkpoint_keep": "qkv"},
        {"h3_checkpoint_keep": "mlp"},
        {"h3_advanced_options": "--compile --compile_fullgraph"},
        {"h3_checkpoint_keep": "adaln"},
    ],
)
def test_tma_conflicts(tmp_path, settings):
    config = _config(tmp_path)
    t = config.h3_full_finetune
    t.h3_bf16_tma_dw = True
    for name, value in settings.items():
        setattr(t, name, value)
    assert "h3_full_finetune.h3_bf16_tma_dw" in validate_full_finetune_config(config)["field_errors"]


@pytest.mark.parametrize(
    "settings",
    [
        {"h3_checkpoint_keep": "attention"},
        {"h3_quartet2_ffn": True},
        {"h3_attention_mxfp8": "forward", "h3_linear_cache_blocks": 1, "h3_linear_cache_mode": "fc1"},
    ],
)
def test_tma_compatible_modes(tmp_path, settings):
    config = _config(tmp_path)
    t = config.h3_full_finetune
    t.h3_bf16_tma_dw = True
    for name, value in settings.items():
        setattr(t, name, value)
    assert validate_full_finetune_config(config)["ok"]


@pytest.mark.parametrize(
    ("field", "value", "quartet"),
    [
        ("h3_freeze_blocks", "0-3", True),
        ("h3_freeze_params", "qkv", True),
        ("h3_freeze_params", "fc1", True),
        ("h3_freeze_blocks", "5-3", False),
        ("h3_freeze_blocks", "50", False),
        ("h3_freeze_params", "x{99999999999999}", False),
        ("h3_freeze_blocks", "1,,3", False),
        ("h3_freeze_params", "valid\n[", False),
    ],
)
def test_freeze_validation(tmp_path, field, value, quartet):
    config = _config(tmp_path)
    t = config.h3_full_finetune
    t.h3_quartet2_ffn = quartet
    t.h3_quartet2_attention = quartet
    t.h3_advanced_options = "--h3_log_step_telemetry"
    setattr(t, field, value)
    assert f"h3_full_finetune.{field}" in validate_full_finetune_config(config)["field_errors"]


@pytest.mark.parametrize(
    "raw",
    [
        "--h3_lora_triton_up_add",
        "--h3_attention_cache_blocks 51",
        "--h3_attention_cache_blocks -1",
        "--h3_attention_cache_blocks 3 --compile_fullgraph",
        "--h3_attention_cache_blocks 3 --gradient_checkpointing_cpu_offload",
        "--h3_attention_cache_blocks 3 --h3_attn_autotune",
        "--h3_ffn_chunk_rows 64",
    ],
)
def test_dense_advanced_conflicts(tmp_path, raw):
    config = _config(tmp_path)
    config.h3_full_finetune.h3_advanced_options = raw
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]


def test_dense_visual_identity_without_sampling(tmp_path):
    config = _config(tmp_path)
    config.caching.h3_text_visual_max_pixels = 262144
    config.caching.cache_text_extra_args = "--h3_text_visual_max_pixels 2048 --h3_text_visual_max_tokens 12"
    assert _args(config).h3_text_visual_max_tokens == 12
    assert _args(config).h3_text_visual_max_pixels == 2048
    assert validate_full_finetune_config(config)["ok"]
    t = config.h3_full_finetune
    t.h3_advanced_options = "--h3_text_visual_max_tokens 0"
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]
    t.h3_advanced_options = "--h3_text_visual_max_pixels 0"
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]
    t.h3_advanced_options = "--h3_attention_cache_blocks 2"
    assert validate_full_finetune_config(config)["ok"]
    t.h3_checkpoint_keep = "attention"
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]
