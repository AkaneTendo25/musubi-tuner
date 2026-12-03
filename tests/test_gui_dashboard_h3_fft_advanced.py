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


def test_allowlisted_actions_exist_in_fft_parser_and_are_visible():
    parser = create_parser()
    page = (
        Path(__file__).parents[1]
        / "src/musubi_tuner/gui_dashboard/frontend/src/routes/training/full-finetune/H3FullFinetune.svelte"
    ).read_text(encoding="utf-8")
    for flag in H3_FFT_ADVANCED_FLAGS:
        assert flag in parser._option_string_actions
        assert flag in page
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
        "--h3_fused_qk_norm_rope",
        "--h3_fused_indexed_adaln",
        "--h3_fused_elementwise",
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
