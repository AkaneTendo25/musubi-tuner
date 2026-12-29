from pathlib import Path

import pytest

from musubi_tuner.gui_dashboard.command_builder import build_slider_training_cmd, build_training_cmd
from musubi_tuner.gui_dashboard.project_schema import DatasetEntry, ProjectConfig
from musubi_tuner.gui_dashboard.validation import validate_slider_config, validate_training_config
from musubi_tuner.minimax_h3_train_learned_context import create_parser as learned_parser
from musubi_tuner.minimax_h3_train_network import create_parser as lora_parser
from musubi_tuner.minimax_h3_train_slider import create_parser as slider_parser


def _config(tmp_path: Path, method: str = "lora") -> ProjectConfig:
    config = ProjectConfig(project_dir=str(tmp_path))
    config.training.model_type = "minimax_h3"
    config.training.h3_training_type = method
    config.training.h3_model = "model.safetensors"
    config.training.dataset_config = str(tmp_path / "dataset.toml")
    config.training.network_dim = 16
    if method == "learned_context":
        config.training.h3_learned_context_init = "context.safetensors"
    return config


def _parse(config: ProjectConfig):
    method = config.training.h3_training_type
    build = build_slider_training_cmd if method == "slider" else build_training_cmd
    parser = {"lora": lora_parser, "learned_context": learned_parser, "slider": slider_parser}[method]()
    command = build(config)
    start = next(index for index, value in enumerate(command) if Path(value).name.startswith("minimax_h3_train_"))
    return command, parser.parse_args(command[start + 1 :])


@pytest.mark.parametrize("method", ["lora", "learned_context", "slider"])
def test_training_options_persist_and_reach_the_active_parser(tmp_path: Path, method: str) -> None:
    config = _config(tmp_path, method)
    values = {
        "resume_as_new_shard": True,
        "h3_reference_route": "qwen_image_only",
        "h3_target_noise_coupling": "shared",
        "h3_image_timestep_sampling": "auto",
        "h3_batched_microbatch": True,
        "h3_teacher_matching": True,
        "h3_teacher_conditions": "subject_ref",
        "h3_teacher_condition_sigma_min": 0.1,
        "h3_teacher_condition_sigma_max": 0.8,
        "h3_teacher_loss_mag_weight": 1.2,
        "h3_teacher_loss_dc_weight": 1.3,
        "h3_teacher_preservation_weight": 1.4,
        "h3_audio_preservation_loss_weight": 0.2,
        "h3_audio_preservation_probability": 0.5,
        "h3_audio_preservation_frames": 22,
        "h3_soar_weight": 0.3,
        "h3_soar_aux_points": 2,
        "h3_soar_rollout_steps": 10,
        "h3_frozen_nvfp4": True,
        "h3_frozen_nvfp4_file": "calibrated.safetensors",
        "h3_frozen_nvfp4_compute": "mxfp8",
        "h3_convrot_int8_fused_bf16_dequant": True,
        "h3_fp8_scaled_mm": True,
        "h3_activation_offload_growth_mib": 4,
        "h3_miowtion_predictor": "predictor.pt",
    }
    for key, value in values.items():
        setattr(config.training, key, value)
    path = tmp_path / "project.json"
    config.save(path)
    restored = ProjectConfig.load(path)
    command, parsed = _parse(restored)
    for key, value in values.items():
        assert getattr(parsed, key) == value
        assert f"--{key}" in command


@pytest.mark.parametrize("method", ["lora", "learned_context", "slider"])
def test_old_projects_do_not_emit_new_h3_options(tmp_path: Path, method: str) -> None:
    config = _config(tmp_path, method)
    old = config.model_dump()
    for key in (
        "resume_as_new_shard",
        "h3_reference_route",
        "h3_target_noise_coupling",
        "h3_image_timestep_sampling",
        "h3_batched_microbatch",
        "h3_teacher_matching",
        "h3_teacher_conditions",
        "h3_teacher_condition_sigma_min",
        "h3_teacher_condition_sigma_max",
        "h3_teacher_loss_mag_weight",
        "h3_teacher_loss_dc_weight",
        "h3_teacher_preservation_weight",
        "h3_audio_preservation_loss_weight",
        "h3_audio_preservation_probability",
        "h3_audio_preservation_frames",
        "h3_soar_weight",
        "h3_soar_aux_points",
        "h3_soar_rollout_steps",
        "h3_frozen_nvfp4",
        "h3_frozen_nvfp4_compute",
        "h3_linear_cache_blocks",
        "h3_linear_cache_mode",
        "h3_linear_cache_max_ram_gib",
        "h3_convrot_int8_fused_bf16_dequant",
        "h3_fp8_scaled_mm",
        "h3_activation_offload_growth_mib",
        "h3_miowtion_predictor",
    ):
        old["training"].pop(key)
    restored = ProjectConfig.model_validate(old)
    command, args = _parse(restored)
    assert not {"--h3_reference_route", "--h3_image_timestep_sampling", "--h3_target_noise_coupling"} & set(command)
    assert (args.h3_reference_route, args.h3_image_timestep_sampling, args.h3_target_noise_coupling) == (
        "dual",
        "auto",
        "independent",
    )


@pytest.mark.parametrize("method", ["lora", "learned_context", "slider"])
@pytest.mark.parametrize("selection", ["field", "extra"])
def test_preview_preserves_explicit_dataset_config(tmp_path: Path, method: str, selection: str) -> None:
    selected = tmp_path / "h3_training_dataset_config.toml"
    selected.write_bytes(b"# user dataset\r\n")
    config = _config(tmp_path, method)
    if selection == "field":
        config.training.dataset_config = str(selected)
    else:
        config.training.dataset_config = ""
        config.training.extra_args = f'--dataset_c "{selected}"'
    _, args = _parse(config)
    assert Path(args.dataset_config) == selected
    assert selected.read_bytes() == b"# user dataset\r\n"


@pytest.mark.parametrize("method", ["lora", "learned_context", "slider"])
def test_h3_manifest_is_rejected_without_overwriting_dataset(tmp_path: Path, method: str) -> None:
    config = _config(tmp_path, method)
    selected = tmp_path / "h3_training_dataset_config.toml"
    selected.write_bytes(b"# user dataset\r\n")
    config.training.dataset_config = ""
    config.training.dataset_manifest = "manifest.json"
    validate = validate_slider_config if method == "slider" else validate_training_config
    assert "training.dataset_manifest" in validate(config)["field_errors"]
    with pytest.raises(ValueError, match="does not support dataset manifests"):
        _parse(config)
    assert selected.read_bytes() == b"# user dataset\r\n"


def test_extra_cli_manifest_is_rejected_before_dataset_export(tmp_path: Path) -> None:
    config = _config(tmp_path)
    selected = tmp_path / "h3_training_dataset_config.toml"
    selected.write_bytes(b"# user dataset\r\n")
    config.training.dataset_config = ""
    config.training.extra_args = "--dataset_manifest manifest.json"
    assert "training.extra_args" in validate_training_config(config)["field_errors"]
    with pytest.raises(ValueError, match="does not support dataset manifests"):
        build_training_cmd(config)
    assert selected.read_bytes() == b"# user dataset\r\n"


def test_extra_validation_and_sample_paths_are_not_overwritten(tmp_path: Path) -> None:
    config = _config(tmp_path)
    validation = tmp_path / "h3_validation_dataset_config.toml"
    prompts = tmp_path / "sample_prompts.generated.txt"
    validation.write_bytes(b"# external validation\r\n")
    prompts.write_bytes(b"external prompts\r\n")
    config.dataset.validation_datasets = [DatasetEntry(type="video", directory=str(tmp_path / "video"))]
    config.training.validate_at_start = True
    config.training.sample_prompts_text = "dashboard prompt"
    config.training.extra_args = f'--validation_dataset_config "{validation}" --sample_prompts "{prompts}"'
    _, args = _parse(config)
    assert Path(args.validation_dataset_config) == validation
    assert Path(args.sample_prompts) == prompts
    assert validation.read_bytes() == b"# external validation\r\n"
    assert prompts.read_bytes() == b"external prompts\r\n"


@pytest.mark.parametrize("selected_kind", ["training", "validation", "sample"])
def test_generated_dataset_paths_avoid_other_selected_inputs(tmp_path: Path, selected_kind: str) -> None:
    config = _config(tmp_path)
    config.training.validate_at_start = True
    config.dataset.validation_datasets = [DatasetEntry(type="video", directory=str(tmp_path / "video"))]
    if selected_kind == "training":
        selected = tmp_path / "h3_validation_dataset_config.toml"
        config.training.dataset_config = str(selected)
    else:
        selected = tmp_path / "h3_training_dataset_config.toml"
        config.training.dataset_config = ""
        if selected_kind == "validation":
            config.training.validation_dataset_config = str(selected)
        else:
            config.training.sample_prompts = str(selected)
    selected.write_bytes(b"# protected input\r\n")
    command, args = _parse(config)
    assert selected.read_bytes() == b"# protected input\r\n"
    generated = args.validation_dataset_config if selected_kind == "training" else args.dataset_config
    assert Path(generated) != selected
    assert Path(generated).is_file()
    assert "--dataset_config" in command


@pytest.mark.parametrize("location", ["field", "extra"])
def test_external_config_prerequisites_are_merged_like_the_trainer(tmp_path: Path, location: str) -> None:
    config = _config(tmp_path)
    path = tmp_path / "trainer.toml"
    path.write_text('[model]\nfp8_base = true\nh3_fp8_quantization_mode = "tensor"\n', encoding="utf-8")
    config.training.h3_fp8_scaled_mm = True
    if location == "field":
        config.training.config_file = str(path)
    else:
        config.training.extra_args = f'--config_file "{path}"'
    assert "training.h3_fp8_scaled_mm" not in validate_training_config(config)["field_errors"]
    config.training.extra_args += " --h3_fp8_quantization_mode block"
    assert "training.h3_fp8_scaled_mm" in validate_training_config(config)["field_errors"]


def test_unreadable_external_config_defers_effective_checks(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.training.h3_fp8_scaled_mm = True
    config.training.config_file = "missing.toml"
    report = validate_training_config(config)
    assert "training.h3_fp8_scaled_mm" not in report["field_errors"]
    assert "training.config_file" in report["field_warnings"]


def test_trainer_toml_paths_are_protected_and_config_only_dataset_is_honored(tmp_path: Path) -> None:
    config = _config(tmp_path)
    selected = tmp_path / "h3_training_dataset_config.toml"
    selected.write_bytes(b"# external dataset\r\n")
    path = tmp_path / "trainer.toml"
    path.write_text(f'[dataset]\ndataset_config = "{selected.as_posix()}"\n', encoding="utf-8")
    config.training.dataset_config = ""
    config.training.config_file = str(path)
    command, _ = _parse(config)
    assert "--dataset_config" not in command
    assert selected.read_bytes() == b"# external dataset\r\n"

    config.dataset.datasets = [DatasetEntry(type="video", directory=str(tmp_path / "video"))]
    command, args = _parse(config)
    assert "--dataset_config" in command
    assert Path(args.dataset_config) != selected
    assert selected.read_bytes() == b"# external dataset\r\n"


def test_unreadable_trainer_toml_cannot_trigger_generated_file_writes(tmp_path: Path) -> None:
    config = _config(tmp_path)
    selected = tmp_path / "h3_training_dataset_config.toml"
    selected.write_bytes(b"# protected input\r\n")
    config.training.dataset_config = ""
    config.training.config_file = "missing.toml"
    command = build_training_cmd(config)
    assert "--config_file" in command
    assert selected.read_bytes() == b"# protected input\r\n"


def test_malformed_extra_cli_remains_previewable_without_writing_inputs(tmp_path: Path) -> None:
    config = _config(tmp_path)
    selected = tmp_path / "h3_training_dataset_config.toml"
    selected.write_bytes(b"# protected input\r\n")
    config.training.dataset_config = ""
    config.training.sample_prompts_text = "dashboard prompt"
    config.training.extra_args = "--reference_video_fps nope"
    command = build_training_cmd(config)
    start = next(index for index, value in enumerate(command) if Path(value).name.startswith("minimax_h3_train_"))
    with pytest.raises(SystemExit):
        lora_parser().parse_args(command[start + 1 :])
    assert "training.extra_args" in validate_training_config(config)["field_errors"]
    assert selected.read_bytes() == b"# protected input\r\n"
    assert not (tmp_path / "sample_prompts.generated.txt").exists()


@pytest.mark.parametrize("selected_kind", ["dataset", "validation", "sample", "trainer", "extra_dataset", "extra_slider"])
def test_h3_slider_preview_preserves_selected_slider_config_filename(tmp_path: Path, selected_kind: str) -> None:
    config = _config(tmp_path, "slider")
    selected = tmp_path / "slider_config.toml"
    selected.write_bytes(b"# selected input\r\n")
    if selected_kind == "dataset":
        config.training.dataset_config = str(selected)
    elif selected_kind == "validation":
        config.training.validation_dataset_config = str(selected)
    elif selected_kind == "sample":
        config.training.sample_prompts = str(selected)
    elif selected_kind == "trainer":
        config.training.config_file = str(selected)
    elif selected_kind == "extra_dataset":
        config.training.dataset_config = ""
        config.training.extra_args = f'--dataset_config "{selected}"'
    else:
        config.training.extra_args = f'--slider_config "{selected}"'
    _, args = _parse(config)
    assert Path(args.slider_config) != selected
    assert Path(args.slider_config).is_file()
    assert selected.read_bytes() == b"# selected input\r\n"


@pytest.mark.parametrize("key", ["validation_dataset_config", "sample_prompts"])
def test_trainer_toml_selected_paths_are_protected_from_generated_training(tmp_path: Path, key: str) -> None:
    config = _config(tmp_path)
    selected = tmp_path / "h3_training_dataset_config.toml"
    selected.write_bytes(b"# selected input\r\n")
    path = tmp_path / "trainer.toml"
    path.write_text(f'[inputs]\n{key} = "{selected.as_posix()}"\n', encoding="utf-8")
    config.training.dataset_config = ""
    config.training.config_file = str(path)
    config.dataset.datasets = [DatasetEntry(type="video", directory=str(tmp_path / "video"))]
    _, args = _parse(config)
    assert Path(args.dataset_config) != selected
    assert Path(args.dataset_config).is_file()
    assert selected.read_bytes() == b"# selected input\r\n"


def test_validation_does_not_write_generated_inputs(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.training.dataset_config = ""
    config.training.sample_prompts_text = "a bird"
    validate_training_config(config)
    assert not (tmp_path / "h3_training_dataset_config.toml").exists()
    assert not (tmp_path / "sample_prompts.generated.txt").exists()


@pytest.mark.parametrize("method", ["lora", "learned_context", "slider"])
def test_effective_extra_cli_overrides_are_validated(tmp_path: Path, method: str) -> None:
    config = _config(tmp_path, method)
    t = config.training
    t.h3_reference_route = "qwen_image_only"
    validate = validate_slider_config if method == "slider" else validate_training_config
    assert "training.h3_reference_route" in validate(config)["field_errors"]
    t.extra_args = "--h3_reference_route=dual --h3_fp8_scaled_mm"
    assert "training.h3_reference_route" not in validate(config)["field_errors"]
    assert "training.h3_fp8_scaled_mm" in validate(config)["field_errors"]
    t.extra_args += " --fp8_base --h3_fp8_quantization_mode tensor"
    assert "training.h3_fp8_scaled_mm" not in validate(config)["field_errors"]


@pytest.mark.parametrize(
    ("field", "value", "error_field"),
    [
        ("resume_as_new_shard", True, "resume_as_new_shard"),
        ("h3_target_noise_coupling", "shared", "h3_target_noise_coupling"),
        ("h3_audio_preservation_probability", 0.0, "h3_audio_preservation_probability"),
        ("h3_audio_preservation_frames", 6, "h3_audio_preservation_frames"),
        ("h3_soar_aux_points", 0, "h3_soar_aux_points"),
        ("h3_frozen_nvfp4_file", "missing.safetensors", "h3_frozen_nvfp4_file"),
        ("h3_frozen_nvfp4_compute", "mxfp8", "h3_frozen_nvfp4_compute"),
        ("h3_convrot_int8_fused_bf16_dequant", True, "h3_convrot_int8_fused_bf16_dequant"),
        ("h3_activation_offload_growth_mib", 4, "h3_activation_offload_growth_mib"),
        ("h3_miowtion_predictor", "predictor.pt", "h3_miowtion_predictor"),
    ],
)
def test_training_options_reject_trainer_incompatible_values(tmp_path: Path, field: str, value, error_field: str) -> None:
    config = _config(tmp_path)
    setattr(config.training, field, value)
    assert f"training.{error_field}" in validate_training_config(config)["field_errors"]


def test_frozen_nvfp4_allows_resident_mode_and_validates_swap_options(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.training.h3_frozen_nvfp4 = True
    config.training.blocks_to_swap = 0
    assert "training.h3_frozen_nvfp4" not in validate_training_config(config)["field_errors"]

    config.training.blocks_to_swap = 8
    config.training.block_swap_h2d_only = False
    assert "training.h3_frozen_nvfp4" in validate_training_config(config)["field_errors"]

    config.training.block_swap_h2d_only = True
    config.training.block_swap_granularity = "block"
    assert "training.h3_frozen_nvfp4" not in validate_training_config(config)["field_errors"]

    config.training.fp8_base = True
    assert "training.h3_frozen_nvfp4" in validate_training_config(config)["field_errors"]

    config.training.fp8_base = False
    config.training.h3_frozen_nvfp4_compute = "w4a4_mxfp8"
    assert "training.h3_frozen_nvfp4_compute" not in validate_training_config(config)["field_errors"]
    config.training.h3_frozen_nvfp4 = False
    assert "training.h3_frozen_nvfp4_compute" in validate_training_config(config)["field_errors"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("h3_teacher_matching", True),
        ("h3_soar_weight", 0.1),
        ("h3_audio_preservation_loss_weight", 0.1),
        ("h3_batched_microbatch", True),
    ],
)
def test_text_slider_rejects_controls_its_training_step_does_not_use(tmp_path: Path, field: str, value) -> None:
    config = _config(tmp_path, "slider")
    config.slider.mode = "text"
    setattr(config.training, field, value)
    assert f"training.{field}" in validate_slider_config(config)["field_errors"]


def test_batched_microbatch_checks_actual_slider_or_context_method(tmp_path: Path) -> None:
    config = _config(tmp_path, "lora")
    config.slider.mode = "paired"
    config.training.h3_batched_microbatch = True
    assert "training.h3_batched_microbatch" in validate_slider_config(config)["field_errors"]
    config.training.h3_training_type = "learned_context"
    assert "training.h3_batched_microbatch" in validate_training_config(config)["field_errors"]


def test_ltx_manifest_and_new_h3_options_do_not_change_ltx_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("musubi_tuner.gui_dashboard.command_builder._find_script", lambda name: name)
    config = _config(tmp_path)
    config.training.model_type = "ltx2"
    config.training.dataset_manifest = "manifest.json"
    before = build_training_cmd(config)
    config.training.h3_teacher_matching = True
    config.training.h3_reference_route = "text_only"
    after = build_training_cmd(config)
    assert before == after
    assert "--dataset_manifest" in after


def test_calibrated_weights_path_trims_whitespace(tmp_path):
    config = _config(tmp_path)
    config.training.h3_frozen_nvfp4_file = "   "
    assert "--h3_frozen_nvfp4_file" not in build_training_cmd(config)
    assert "training.h3_frozen_nvfp4_file" not in validate_training_config(config)["field_errors"]
    config.training.h3_frozen_nvfp4_file = "  calibrated weights.safetensors  "
    command = build_training_cmd(config)
    assert command[command.index("--h3_frozen_nvfp4_file") + 1] == "calibrated weights.safetensors"


def test_training_controls_are_visible() -> None:
    source = (Path(__file__).parents[1] / "src/musubi_tuner/gui_dashboard/frontend/src/routes/training/+page.svelte").read_text(
        encoding="utf-8"
    )
    for key in (
        "resume_as_new_shard",
        "h3_reference_route",
        "h3_target_noise_coupling",
        "h3_image_timestep_sampling",
        "h3_batched_microbatch",
        "h3_teacher_matching",
        "h3_teacher_conditions",
        "h3_teacher_condition_sigma_min",
        "h3_teacher_condition_sigma_max",
        "h3_teacher_loss_mag_weight",
        "h3_teacher_loss_dc_weight",
        "h3_teacher_preservation_weight",
        "h3_audio_preservation_loss_weight",
        "h3_audio_preservation_probability",
        "h3_audio_preservation_frames",
        "h3_soar_weight",
        "h3_soar_aux_points",
        "h3_soar_rollout_steps",
        "h3_frozen_nvfp4",
        "h3_frozen_nvfp4_compute",
        "h3_linear_cache_blocks",
        "h3_linear_cache_mode",
        "h3_linear_cache_max_ram_gib",
        "h3_convrot_int8_fused_bf16_dequant",
        "h3_fp8_scaled_mm",
        "h3_activation_offload_growth_mib",
        "h3_miowtion_predictor",
        "reference_image_size_mode",
        "reference_image_max_pixels",
        "h3_dop_caption_mode",
        "h3_two_teacher_snapshot_step",
        "h3_attention_cache_blocks",
        "h3_sigma_sqrt_max_weight",
    ):
        assert f'fieldPath="training.{key}"' in source


def test_lora_cache_storage_and_attention_warning(tmp_path):
    config = _config(tmp_path)
    t = config.training
    command, args = _parse(config)
    assert args.h3_linear_cache_dtype == "bf16" and "--h3_linear_cache_dtype" not in command
    assert "--h3_quartet2_attention" not in lora_parser()._option_string_actions
    t.h3_linear_cache_dtype = "fp8"
    assert "training.h3_linear_cache_dtype" in validate_training_config(config)["field_errors"]
    t.gradient_checkpointing = t.sdpa = True
    t.h3_linear_cache_blocks = 2
    assert _parse(config)[1].h3_linear_cache_dtype == "fp8"
    for mode in ("sm120_fp8", "sm120_fp8_hadamard"):
        t.h3_attention_kernel = mode
        report = validate_training_config(config)
        assert "training.h3_linear_cache_dtype" not in report["field_errors"]
        assert "training.h3_attention_kernel" not in report["field_errors"]
        assert ("training.h3_attention_kernel" in report["field_warnings"]) == (mode == "sm120_fp8")
