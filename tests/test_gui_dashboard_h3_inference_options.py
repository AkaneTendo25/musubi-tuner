from pathlib import Path

import pytest

from musubi_tuner.gui_dashboard.command_builder import build_inference_cmd
from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.gui_dashboard.validation import validate_inference_config
from musubi_tuner.minimax_h3_generate_video import create_parser


def _config(tmp_path: Path) -> ProjectConfig:
    config = ProjectConfig(project_dir=str(tmp_path))
    config.inference.h3_model = "h3.safetensors"
    config.inference.h3_text_encoder = "qwen.safetensors"
    config.inference.h3_video_vae = "vae.safetensors"
    config.inference.h3_audio_vae = "audio-vae.safetensors"
    config.inference.output_dir = str(tmp_path / "generated")
    return config


def _parsed(config: ProjectConfig):
    return create_parser().parse_args(build_inference_cmd(config)[3:])


def test_h3_inference_old_project_defaults_are_preserved(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.inference.prompt = "a bird"
    legacy = config.model_dump()
    for field in (
        "h3_sampler",
        "h3_base_schedule",
        "h3_sde_eta",
        "h3_video_shift",
        "h3_audio_shift",
        "h3_res_c2",
        "h3_target_noise_coupling",
        "h3_reference_route",
        "h3_learned_contexts",
        "h3_learned_context_composition",
        "h3_frame_count",
    ):
        legacy["inference"].pop(field)
    restored = ProjectConfig.model_validate(legacy)
    command = build_inference_cmd(restored)
    assert all(flag not in command for flag in ("--sampler", "--base_schedule", "--h3_reference_route"))
    args = _parsed(restored)
    assert (args.sampler, args.base_schedule, args.sde_eta, args.video_shift, args.audio_shift, args.res_c2) == (
        "euler",
        "linear",
        0.0,
        12.0,
        3.0,
        0.5,
    )
    assert args.prompt == "a bird"
    assert args.from_file is None
    assert args.output == tmp_path / "generated" / "minimax_h3_sample.mp4"


def test_h3_inference_options_persist_and_reach_parser(tmp_path: Path) -> None:
    config = _config(tmp_path)
    i = config.inference
    i.from_file = "prompts.txt"
    i.h3_sampler = "sde"
    i.h3_base_schedule = "beta57"
    i.h3_sde_eta = 0.2
    i.h3_video_shift = 10.0
    i.h3_audio_shift = 4.0
    i.h3_res_c2 = 0.5
    i.h3_target_noise_coupling = "shared"
    i.h3_reference_route = "text_only"
    i.h3_learned_contexts = '"first context.safetensors" second.safetensors'
    i.h3_learned_context_multipliers = "0.5 1.0"
    i.h3_learned_context_composition = "replace"
    path = tmp_path / "project.json"
    config.save(path)
    restored = ProjectConfig.load(path)
    args = _parsed(restored)
    assert args.from_file == Path("prompts.txt")
    assert args.prompt is None
    assert args.output == tmp_path / "generated"
    assert (args.sampler, args.base_schedule, args.sde_eta, args.video_shift, args.audio_shift, args.res_c2) == (
        "sde",
        "beta57",
        0.2,
        10.0,
        4.0,
        0.5,
    )
    assert (args.h3_target_noise_coupling, args.h3_reference_route, args.h3_learned_context_composition) == (
        "shared",
        "text_only",
        "replace",
    )
    assert args.h3_learned_context == [Path("first context.safetensors"), Path("second.safetensors")]
    assert args.h3_learned_context_multiplier == [0.5, 1.0]
    assert "inference.prompt" not in validate_inference_config(restored)["field_errors"]


@pytest.mark.parametrize(
    ("prompt", "from_file", "extra", "conflict", "batch"),
    [
        ("a bird", "prompts.txt", "", True, True),
        ("a bird", "", "--from_f prompts.txt", True, True),
        ("a bird", "prompts.txt", "--prom=", False, True),
        ("", "", '--prom "a bird"', False, False),
        ("", "", "--from_f prompts.txt", False, True),
        ("", "", "", False, False),
    ],
)
def test_h3_prompt_file_and_extra_cli_match_parser(
    tmp_path: Path, prompt: str, from_file: str, extra: str, conflict: bool, batch: bool
) -> None:
    config = _config(tmp_path)
    config.inference.prompt = prompt
    config.inference.from_file = from_file
    config.inference.extra_args = extra
    args = _parsed(config)
    assert bool(args.from_file) is batch
    assert (bool(args.from_file) and bool(args.prompt)) is conflict
    assert args.output == (tmp_path / "generated" if batch else tmp_path / "generated" / "minimax_h3_sample.mp4")
    errors = validate_inference_config(config)["field_errors"]
    assert ("inference.from_file" in errors) is conflict
    assert ("inference.prompt" in errors) is (not args.prompt and not args.from_file)


def test_h3_sampler_validation_uses_final_extra_args(tmp_path: Path) -> None:
    config = _config(tmp_path)
    i = config.inference
    i.prompt = "a bird"
    i.h3_sampler = "sde"
    i.h3_sde_eta = 0.4
    assert "inference.h3_sampler" not in validate_inference_config(config)["field_errors"]
    i.h3_reference_image = "reference.png"
    assert "inference.h3_sampler" in validate_inference_config(config)["field_errors"]
    i.extra_args = "--sampl=euler --sde_e=0"
    args = _parsed(config)
    assert (args.sampler, args.sde_eta) == ("euler", 0.0)
    assert "inference.h3_sampler" not in validate_inference_config(config)["field_errors"]
    i.extra_args = "--sampl=res_2s --res-c2=0"
    assert "inference.h3_sampler" in validate_inference_config(config)["field_errors"]


def test_h3_whitespace_prompt_is_invalid_and_conflicts_with_prompt_file(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.inference.prompt = "  "
    assert "inference.prompt" in validate_inference_config(config)["field_errors"]
    config.inference.from_file = "prompts.txt"
    assert "inference.from_file" in validate_inference_config(config)["field_errors"]


@pytest.mark.parametrize(
    ("prompt", "from_file", "inspect", "extra", "conflict"),
    [
        ("", "prompts.txt", True, "", True),
        ("", "", True, "--from_f prompts.txt", True),
        ("", "prompts.txt", False, "--insp", True),
        ("", "", False, "--from_f prompts.txt --insp", True),
        ("a bird", "", True, "", False),
        ("", "prompts.txt", False, "", False),
    ],
)
def test_h3_inspect_rejects_effective_prompt_file(
    tmp_path: Path, prompt: str, from_file: str, inspect: bool, extra: str, conflict: bool
) -> None:
    config = _config(tmp_path)
    config.inference.prompt = prompt
    config.inference.from_file = from_file
    config.inference.h3_inspect = inspect
    config.inference.extra_args = extra
    args = _parsed(config)
    assert (bool(args.from_file) and args.inspect) is conflict
    assert ("inference.h3_inspect" in validate_inference_config(config)["field_errors"]) is conflict


def test_h3_unknown_extra_args_fail_like_the_real_parser(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.inference.prompt = "a bird"
    config.inference.extra_args = "--samplre sde"
    command = build_inference_cmd(config)
    with pytest.raises(SystemExit):
        create_parser().parse_args(command[3:])
    errors = validate_inference_config(config)["field_errors"]
    assert "unrecognized arguments" in " ".join(errors["inference.extra_args"])


@pytest.mark.parametrize("reference_field", [None, "h3_reference_video"])
def test_h3_nondual_route_requires_compatible_image_conditions(tmp_path: Path, reference_field: str | None) -> None:
    config = _config(tmp_path)
    i = config.inference
    i.prompt = "a bird"
    i.h3_reference_route = "text_only"
    if reference_field:
        setattr(i, reference_field, "reference.mp4")
    assert "inference.h3_reference_route" in validate_inference_config(config)["field_errors"]
    i.extra_args = "--h3_reference_r dual"
    assert _parsed(config).h3_reference_route == "dual"
    assert "inference.h3_reference_route" not in validate_inference_config(config)["field_errors"]


def test_h3_nondual_route_accepts_image_reference_and_rejects_one_frame_keyframe(tmp_path: Path) -> None:
    config = _config(tmp_path)
    i = config.inference
    i.prompt = "a bird"
    i.h3_reference_route = "text_only"
    i.h3_reference_image = "reference.png"
    assert "inference.h3_reference_route" not in validate_inference_config(config)["field_errors"]
    i.h3_reference_route = "dual"
    i.h3_reference_image = ""
    i.h3_one_frame = True
    i.h3_keyframes = "0:keyframe.png"
    assert "inference.h3_keyframes" in validate_inference_config(config)["field_errors"]


@pytest.mark.parametrize(
    ("typed_options", "extra", "valid"),
    [
        ("", "--one_frame target_index=24,control_index=0", True),
        ("target_index=24,control_index=0;48", "--one_frame target_index=24,control_index=0", True),
        ("target_index=24,control_index=0", "--one_frame target_index=24,control_index=0;48", False),
        ("", "", False),
    ],
)
def test_h3_one_frame_control_indices_follow_effective_extra_cli(
    tmp_path: Path, typed_options: str, extra: str, valid: bool
) -> None:
    from musubi_tuner.minimax_h3_generate_video import request_from_args

    config = _config(tmp_path)
    i = config.inference
    i.prompt = "a bird"
    i.h3_one_frame = True
    i.h3_condition_images = "control.png"
    i.h3_one_frame_options = typed_options
    i.extra_args = extra
    args = _parsed(config)
    if valid:
        request_from_args(args).validate(check_files=False)
    else:
        with pytest.raises(ValueError):
            request_from_args(args)
    errors = validate_inference_config(config)["field_errors"]
    assert ("inference.h3_one_frame_options" not in errors) is valid


def test_h3_one_frame_counts_extra_cli_condition_images(tmp_path: Path) -> None:
    config = _config(tmp_path)
    i = config.inference
    i.prompt = "a bird"
    i.h3_one_frame = True
    i.h3_condition_images = "first.png"
    i.h3_one_frame_options = "target_index=24,control_index=0"
    i.extra_args = "--condition_image second.png"
    assert "inference.h3_one_frame_options" in validate_inference_config(config)["field_errors"]
    i.extra_args += " --one_frame target_index=24,control_index=0;48"
    assert _parsed(config).condition_image == ["first.png", "second.png"]
    assert "inference.h3_one_frame_options" not in validate_inference_config(config)["field_errors"]


def test_h3_effective_component_paths_and_direct_inspect(tmp_path: Path) -> None:
    config = _config(tmp_path)
    i = config.inference
    i.prompt = "a bird"
    i.h3_model = ""
    i.h3_text_encoder = i.h3_video_vae = i.h3_audio_vae = ""
    i.extra_args = "--model h3.safetensors --text_encoder qwen.safetensors --vae vae.safetensors --audio_vae audio.safetensors"
    args = _parsed(config)
    assert (args.model, args.text_encoder, args.vae, args.audio_vae) == (
        Path("h3.safetensors"),
        Path("qwen.safetensors"),
        Path("vae.safetensors"),
        Path("audio.safetensors"),
    )
    errors = validate_inference_config(config)["field_errors"]
    assert (
        not {"inference.h3_model", "inference.h3_text_encoder", "inference.h3_video_vae", "inference.h3_audio_vae"} & errors.keys()
    )
    i.extra_args = "--model h3.safetensors --insp"
    errors = validate_inference_config(config)["field_errors"]
    assert (
        not {"inference.h3_model", "inference.h3_text_encoder", "inference.h3_video_vae", "inference.h3_audio_vae"} & errors.keys()
    )


@pytest.mark.parametrize("multiplier", ["nan", "inf", "-inf", "1e39", "-1e39"])
def test_h3_learned_context_multiplier_must_be_finite_in_runtime_dtype(tmp_path: Path, multiplier: str) -> None:
    config = _config(tmp_path)
    config.inference.prompt = "a bird"
    config.inference.h3_learned_contexts = "context.safetensors"
    config.inference.extra_args = f"--h3_learned_context_multiplier={multiplier}"
    assert "inference.h3_learned_context_multipliers" in validate_inference_config(config)["field_errors"]
    config.inference.h3_inspect = True
    assert "inference.h3_learned_context_multipliers" not in validate_inference_config(config)["field_errors"]


def test_h3_audio_vae_is_optional_for_single_images_and_prompt_files(tmp_path: Path) -> None:
    config = _config(tmp_path)
    i = config.inference
    i.prompt = "a bird"
    i.h3_audio_vae = ""
    assert "inference.h3_audio_vae" in validate_inference_config(config)["field_errors"]
    i.h3_one_frame = True
    assert "inference.h3_audio_vae" not in validate_inference_config(config)["field_errors"]
    i.h3_one_frame = False
    i.prompt = ""
    i.from_file = "prompts.txt"
    assert "inference.h3_audio_vae" not in validate_inference_config(config)["field_errors"]


def test_h3_explicit_frame_count_and_extra_override(tmp_path: Path) -> None:
    config = _config(tmp_path)
    i = config.inference
    i.prompt = "a bird"
    i.h3_frame_count = 21
    assert _parsed(config).frame_count == 21
    assert "inference.h3_frame_count" in validate_inference_config(config)["field_errors"]
    i.extra_args = "--frame_c=22 --duration=2"
    assert _parsed(config).frame_count == 22
    errors = validate_inference_config(config)["field_errors"]
    assert "inference.h3_frame_count" not in errors
    assert "inference.h3_duration" not in errors
    i.extra_args = "--frame_c=1"
    args = _parsed(config)
    assert args.frame_count == 1
    assert args.output.suffix == ".png"
    assert "inference.h3_frame_count" not in validate_inference_config(config)["field_errors"]
    i.h3_one_frame = True
    i.extra_args = "--frame_count 22"
    assert "inference.h3_one_frame" in validate_inference_config(config)["field_errors"]


def test_h3_existing_image_sizing_and_two_pass_controls_reach_parser(tmp_path: Path) -> None:
    config = _config(tmp_path)
    i = config.inference
    i.prompt = "a bird"
    i.h3_image_mode = "first"
    i.h3_first_frame = "first.png"
    i.h3_image_frame_count = 22
    i.h3_select_frame = 3
    i.h3_reference_image_size_mode = "target_area"
    i.h3_reference_image_max_pixels = 262144
    i.h3_first_pass_scale = 0.5
    i.h3_first_pass_steps = 8
    i.h3_second_pass_strength = 0.6
    i.h3_first_pass_lora = True
    i.h3_latent_upscaler = "upscaler.safetensors"
    i.h3_latent_upscale_scale = 2.0
    args = _parsed(config)
    assert (args.h3_image_mode, args.h3_image_frame_count, args.h3_select_frame) == ("first", 22, 3)
    assert (args.reference_image_size_mode, args.reference_image_max_pixels) == ("target_area", 262144)
    assert (args.first_pass_scale, args.first_pass_steps, args.second_pass_strength, args.first_pass_lora) == (0.5, 8, 0.6, True)
    assert (args.latent_upscaler, args.latent_upscale_scale) == (Path("upscaler.safetensors"), 2.0)
    assert args.output.suffix == ".png"
    i.extra_args = "--h3_image_mode none"
    i.h3_first_frame = ""
    assert _parsed(config).output.suffix == ".mp4"
    assert "inference.h3_first_frame" not in validate_inference_config(config)["field_errors"]


def test_h3_shared_noise_and_learned_context_validation(tmp_path: Path) -> None:
    config = _config(tmp_path)
    i = config.inference
    i.prompt = "a bird"
    i.h3_target_noise_coupling = "shared"
    i.h3_learned_context_multipliers = "0.5"
    errors = validate_inference_config(config)["field_errors"]
    assert "inference.h3_target_noise_coupling" in errors
    assert "inference.h3_learned_context_multipliers" in errors
    i.h3_one_frame = True
    i.h3_one_frame_options = "target_indices=0;24"
    i.extra_args = "--h3_learned_context context.safetensors"
    errors = validate_inference_config(config)["field_errors"]
    assert "inference.h3_target_noise_coupling" not in errors
    assert "inference.h3_learned_context_multipliers" not in errors


def test_h3_controls_do_not_change_ltx_inference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # LTX-2's separate generator is not present on this branch.
    monkeypatch.setattr("musubi_tuner.gui_dashboard.command_builder._find_script", lambda name: name)
    config = _config(tmp_path)
    i = config.inference
    i.model_type = "ltx2"
    i.prompt = "a bird"
    i.from_file = "prompts.txt"
    before = build_inference_cmd(config)
    i.h3_sampler = "sde"
    i.h3_reference_route = "text_only"
    i.h3_learned_contexts = "context.safetensors"
    assert build_inference_cmd(config) == before


def test_h3_inference_controls_are_present() -> None:
    source = (Path(__file__).parents[1] / "src/musubi_tuner/gui_dashboard/frontend/src/routes/inference/+page.svelte").read_text(
        encoding="utf-8"
    )
    for field in (
        "from_file",
        "h3_sampler",
        "h3_base_schedule",
        "h3_sde_eta",
        "h3_video_shift",
        "h3_audio_shift",
        "h3_res_c2",
        "h3_target_noise_coupling",
        "h3_reference_route",
        "h3_learned_contexts",
        "h3_learned_context_composition",
        "h3_image_mode",
        "h3_image_frame_count",
        "h3_select_frame",
        "h3_frame_count",
        "h3_reference_image_size_mode",
        "h3_reference_image_max_pixels",
        "h3_first_pass_scale",
        "h3_first_pass_steps",
        "h3_second_pass_strength",
        "h3_latent_upscaler",
        "h3_latent_upscale_scale",
        "h3_first_pass_lora",
    ):
        assert f'fieldPath="inference.{field}"' in source
