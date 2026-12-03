from pathlib import Path

import pytest

from musubi_tuner.gui_dashboard.command_builder import (
    build_cache_text_cmd,
    build_inference_cmd,
    build_slider_training_cmd,
    build_training_cmd,
)
from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.gui_dashboard.validation import (
    _H3_CONDITIONER_OPTION_PREFIXES,
    validate_cache_text_config,
    validate_inference_config,
    validate_slider_config,
    validate_training_config,
)
from musubi_tuner.minimax_h3.assets import default_text_encoder_assets
from musubi_tuner.minimax_h3_cache_text_encoder_outputs import create_parser as cache_parser
from musubi_tuner.minimax_h3_generate_video import create_parser as inference_parser
from musubi_tuner.minimax_h3_train_learned_context import create_parser as learned_context_parser
from musubi_tuner.minimax_h3_train_network import create_parser as training_parser
from musubi_tuner.minimax_h3_train_slider import create_parser as slider_parser


def _config(tmp_path: Path) -> ProjectConfig:
    config = ProjectConfig(project_dir=str(tmp_path))
    config.caching.h3_text_encoder = "qwen.safetensors"
    config.caching.h3_video_vae = "vae.safetensors"
    config.caching.h3_audio_vae = "audio-vae.safetensors"
    config.training.h3_model = "h3.safetensors"
    config.training.network_dim = 16
    config.inference.h3_model = "h3.safetensors"
    config.inference.prompt = "a scene"
    return config


def _parse(command: list[str], script: str, parser):
    index = next(i for i, value in enumerate(command) if value.endswith(script))
    return parser().parse_args(command[index + 1 :])


@pytest.mark.parametrize("tokenizer", ["", "   ", "custom/tokenizer"])
@pytest.mark.parametrize("route", ["cache", "inference", "sample", "learned_context", "slider"])
def test_tokenizer_uses_bundled_default_or_explicit_path(tmp_path: Path, tokenizer: str, route: str) -> None:
    config = _config(tmp_path)
    config.caching.h3_tokenizer = tokenizer
    if route == "cache":
        command = build_cache_text_cmd(config)
        parser, script = cache_parser, "minimax_h3_cache_text_encoder_outputs.py"
        report = validate_cache_text_config(config)
    elif route == "inference":
        command = build_inference_cmd(config)
        parser, script = inference_parser, "minimax_h3_generate_video.py"
        report = validate_inference_config(config)
    elif route == "sample":
        config.training.sample_prompts = "prompts.txt"
        command = build_training_cmd(config)
        parser, script = training_parser, "minimax_h3_train_network.py"
        report = validate_training_config(config)
    elif route == "learned_context":
        config.training.h3_training_type = "learned_context"
        config.training.h3_learned_context_init_prompt = "concept"
        command = build_training_cmd(config)
        parser, script = learned_context_parser, "minimax_h3_train_learned_context.py"
        report = validate_training_config(config)
    else:
        config.slider.mode = "text"
        config.slider.targets[0].positive = "bright"
        config.slider.targets[0].negative = "dark"
        command = build_slider_training_cmd(config)
        parser, script = slider_parser, "minimax_h3_train_slider.py"
        report = validate_slider_config(config)

    parsed = _parse(command, script, parser)
    assert parsed.tokenizer == (Path(tokenizer) if tokenizer.strip() else default_text_encoder_assets())
    assert ("--tokenizer" in command) == bool(tokenizer.strip())
    assert "caching.h3_tokenizer" not in report["field_errors"]
    assert "inference.h3_tokenizer" not in report["field_errors"]


def test_inference_tokenizer_override_and_fallback(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.caching.h3_tokenizer = "caching/tokenizer"
    config.inference.h3_tokenizer = " "
    assert _parse(build_inference_cmd(config), "minimax_h3_generate_video.py", inference_parser).tokenizer == Path(
        "caching/tokenizer"
    )
    config.inference.h3_tokenizer = "inference/tokenizer"
    assert _parse(build_inference_cmd(config), "minimax_h3_generate_video.py", inference_parser).tokenizer == Path(
        "inference/tokenizer"
    )


def test_legacy_inference_conditioner_fields_preserve_inheritance_and_overrides(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.caching.h3_text_encoder_quantization = "nvfp4_awq"
    config.caching.h3_text_encoder_blocks_to_stream = 40
    legacy = config.model_dump()
    del legacy["inference"]["h3_text_encoder_quantization_inherit"]
    del legacy["inference"]["h3_text_encoder_blocks_to_stream_inherit"]
    restored = ProjectConfig.model_validate(legacy)
    args = _parse(build_inference_cmd(restored), "minimax_h3_generate_video.py", inference_parser)
    assert (args.text_encoder_quantization, args.h3_text_encoder_blocks_to_stream) == ("nvfp4_awq", 40)

    legacy["inference"]["h3_text_encoder_quantization"] = "nvfp4"
    legacy["inference"]["h3_text_encoder_blocks_to_stream"] = 12
    restored = ProjectConfig.model_validate(legacy)
    args = _parse(build_inference_cmd(restored), "minimax_h3_generate_video.py", inference_parser)
    assert (args.text_encoder_quantization, args.h3_text_encoder_blocks_to_stream) == ("nvfp4", 12)


def test_inference_default_omission_and_independent_overrides(tmp_path: Path) -> None:
    config = _config(tmp_path)
    command = build_inference_cmd(config)
    assert "--text_encoder_quantization" not in command
    assert "--h3_text_encoder_blocks_to_stream" not in command
    args = _parse(command, "minimax_h3_generate_video.py", inference_parser)
    assert (args.text_encoder_quantization, args.h3_text_encoder_blocks_to_stream) == ("none", 0)

    config.caching.h3_text_encoder_quantization = "nvfp4_awq"
    config.caching.h3_text_encoder_blocks_to_stream = 40
    config.inference.h3_text_encoder_quantization = "nf4"
    config.inference.h3_text_encoder_quantization_inherit = False
    config.inference.h3_text_encoder_blocks_to_stream_inherit = False
    args = _parse(build_inference_cmd(config), "minimax_h3_generate_video.py", inference_parser)
    assert (args.text_encoder_quantization, args.h3_text_encoder_blocks_to_stream) == ("nf4", 0)
    assert "inference.h3_text_encoder_blocks_to_stream" not in validate_inference_config(config)["field_errors"]

    config.inference.h3_text_encoder_quantization_inherit = True
    config.inference.h3_text_encoder_blocks_to_stream = 12
    config.inference.h3_text_encoder_blocks_to_stream_inherit = True
    args = _parse(build_inference_cmd(config), "minimax_h3_generate_video.py", inference_parser)
    assert (args.text_encoder_quantization, args.h3_text_encoder_blocks_to_stream) == ("nvfp4_awq", 40)


def test_explicit_inference_bf16_and_zero_survive_save_reload(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.caching.h3_text_encoder_quantization = "nvfp4_awq"
    config.caching.h3_text_encoder_blocks_to_stream = 40
    config.caching.h3_nvfp4_scaled_mm = True
    config.inference.h3_text_encoder_quantization = "none"
    config.inference.h3_text_encoder_quantization_inherit = False
    config.inference.h3_text_encoder_blocks_to_stream = 0
    config.inference.h3_text_encoder_blocks_to_stream_inherit = False
    path = tmp_path / "project.json"
    config.save(path)
    config = ProjectConfig.load(path)

    command = build_inference_cmd(config)
    args = _parse(command, "minimax_h3_generate_video.py", inference_parser)
    assert (args.text_encoder_quantization, args.h3_text_encoder_blocks_to_stream) == ("none", 0)
    assert command[command.index("--text_encoder_quantization") + 1] == "none"
    assert command[command.index("--h3_text_encoder_blocks_to_stream") + 1] == "0"
    assert "--h3_nvfp4_scaled_mm" not in command
    assert validate_inference_config(config)["ok"]

    config.inference.h3_text_encoder_quantization_inherit = True
    config.inference.h3_text_encoder_blocks_to_stream_inherit = True
    config.save(path)
    config = ProjectConfig.load(path)
    args = _parse(build_inference_cmd(config), "minimax_h3_generate_video.py", inference_parser)
    assert (args.text_encoder_quantization, args.h3_text_encoder_blocks_to_stream, args.h3_nvfp4_scaled_mm) == (
        "nvfp4_awq",
        40,
        True,
    )


def test_inference_validation_uses_effective_conditioner_values(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.caching.h3_text_encoder_quantization = "int8"
    config.caching.h3_text_encoder_blocks_to_stream = 20
    assert "inference.h3_text_encoder_blocks_to_stream" in validate_inference_config(config)["field_errors"]
    assert "caching.h3_text_encoder_blocks_to_stream" in validate_cache_text_config(config)["field_errors"]

    config.inference.h3_text_encoder_blocks_to_stream_inherit = False
    assert "inference.h3_text_encoder_blocks_to_stream" not in validate_inference_config(config)["field_errors"]
    config.inference.h3_text_encoder_blocks_to_stream = 51
    assert "inference.h3_text_encoder_blocks_to_stream" in validate_inference_config(config)["field_errors"]
    config.inference.h3_text_encoder_blocks_to_stream = 0
    config.inference.h3_text_encoder_quantization_inherit = False
    config.inference.h3_nvfp4_scaled_mm = True
    assert "inference.h3_nvfp4_scaled_mm" in validate_inference_config(config)["field_errors"]


@pytest.mark.parametrize("route", ["cache", "inference"])
@pytest.mark.parametrize(
    "extra",
    [
        "--h3_text_encoder_blocks_to_stream 0",
        "--h3_text_encoder_blocks_to_stream=0",
        "--h3_text_encoder_blocks_to_stream 7 --h3_text_encoder_blocks_to_stream=0",
    ],
)
def test_extra_stream_override_matches_actual_parser(tmp_path: Path, route: str, extra: str) -> None:
    config = _config(tmp_path)
    config.caching.h3_text_encoder_blocks_to_stream = 20
    if route == "cache":
        config.caching.h3_text_encoder_quantization = "int8"
        config.caching.cache_text_extra_args = extra
        command = build_cache_text_cmd(config)
        args = _parse(command, "minimax_h3_cache_text_encoder_outputs.py", cache_parser)
        report = validate_cache_text_config(config)
        field = "caching.h3_text_encoder_blocks_to_stream"
    else:
        config.caching.h3_text_encoder_quantization = "nvfp4"
        config.inference.h3_text_encoder_quantization = "int8"
        config.inference.extra_args = extra
        command = build_inference_cmd(config)
        args = _parse(command, "minimax_h3_generate_video.py", inference_parser)
        report = validate_inference_config(config)
        field = "inference.h3_text_encoder_blocks_to_stream"
    assert (args.text_encoder_quantization, args.h3_text_encoder_blocks_to_stream) == ("int8", 0)
    assert field not in report["field_errors"]


@pytest.mark.parametrize("route", ["cache", "inference"])
def test_extra_quantization_and_stream_flags_are_checked_together(tmp_path: Path, route: str) -> None:
    config = _config(tmp_path)
    extra = "--text_encoder_quantization nvfp4 --text_encoder_quantization=nf4 --h3_text_encoder_blocks_to_stream=5"
    if route == "cache":
        config.caching.cache_text_extra_args = extra
        command = build_cache_text_cmd(config)
        args = _parse(command, "minimax_h3_cache_text_encoder_outputs.py", cache_parser)
        report = validate_cache_text_config(config)
        field = "caching.h3_text_encoder_blocks_to_stream"
    else:
        config.inference.extra_args = extra
        command = build_inference_cmd(config)
        args = _parse(command, "minimax_h3_generate_video.py", inference_parser)
        report = validate_inference_config(config)
        field = "inference.h3_text_encoder_blocks_to_stream"
    assert (args.text_encoder_quantization, args.h3_text_encoder_blocks_to_stream) == ("nf4", 5)
    assert field in report["field_errors"]


@pytest.mark.parametrize("route", ["cache", "inference"])
@pytest.mark.parametrize("flag", ["--h3_nvfp4_scaled_mm", "--nvfp4_scaled_mm"])
def test_extra_scaled_mm_and_quantization_match_actual_parser(tmp_path: Path, route: str, flag: str) -> None:
    config = _config(tmp_path)
    extra_field = "cache_text_extra_args" if route == "cache" else "extra_args"
    section = config.caching if route == "cache" else config.inference
    build = build_cache_text_cmd if route == "cache" else build_inference_cmd
    validate = validate_cache_text_config if route == "cache" else validate_inference_config
    script = "minimax_h3_cache_text_encoder_outputs.py" if route == "cache" else "minimax_h3_generate_video.py"
    parser = cache_parser if route == "cache" else inference_parser
    field = f"{'caching' if route == 'cache' else 'inference'}.h3_nvfp4_scaled_mm"

    setattr(section, extra_field, f"{flag} --text_encoder_quantization=nvfp4_awq")
    args = _parse(build(config), script, parser)
    assert (args.text_encoder_quantization, args.h3_nvfp4_scaled_mm) == ("nvfp4_awq", True)
    assert field not in validate(config)["field_errors"]
    setattr(section, extra_field, f"{flag} --text_encoder_quantization none")
    args = _parse(build(config), script, parser)
    assert (args.text_encoder_quantization, args.h3_nvfp4_scaled_mm) == ("none", True)
    assert field in validate(config)["field_errors"]


@pytest.mark.parametrize("route", ["cache", "inference"])
@pytest.mark.parametrize("extra", ["--h3_text_encoder_blocks_to_stream=not-a-number", "--text_encoder_quantization invalid"])
def test_invalid_conditioner_extra_args_keep_other_errors(tmp_path: Path, route: str, extra: str) -> None:
    config = _config(tmp_path)
    config.caching.h3_text_encoder = ""
    if route == "cache":
        config.caching.cache_text_extra_args = extra
        command = build_cache_text_cmd(config)
        report = validate_cache_text_config(config)
        script, parser = "minimax_h3_cache_text_encoder_outputs.py", cache_parser
        fields = ("caching.cache_text_extra_args", "caching.h3_text_encoder")
    else:
        config.inference.extra_args = extra
        command = build_inference_cmd(config)
        report = validate_inference_config(config)
        script, parser = "minimax_h3_generate_video.py", inference_parser
        fields = ("inference.extra_args", "inference.h3_text_encoder")
    with pytest.raises(SystemExit):
        _parse(command, script, parser)
    assert all(field in report["field_errors"] for field in fields)


@pytest.mark.parametrize("route", ["cache", "inference"])
def test_overriding_awq_quantization_keeps_emitted_scaled_mm_flag(tmp_path: Path, route: str) -> None:
    config = _config(tmp_path)
    config.caching.h3_text_encoder_quantization = "nvfp4_awq"
    config.caching.h3_nvfp4_scaled_mm = True
    if route == "cache":
        config.caching.cache_text_extra_args = "--text_encoder_quantization=none"
        args = _parse(build_cache_text_cmd(config), "minimax_h3_cache_text_encoder_outputs.py", cache_parser)
        report = validate_cache_text_config(config)
        field = "caching.h3_nvfp4_scaled_mm"
    else:
        config.inference.extra_args = "--text_encoder_quantization=none"
        args = _parse(build_inference_cmd(config), "minimax_h3_generate_video.py", inference_parser)
        report = validate_inference_config(config)
        field = "inference.h3_nvfp4_scaled_mm"
    assert (args.text_encoder_quantization, args.h3_nvfp4_scaled_mm) == ("none", True)
    assert field in report["field_errors"]


@pytest.mark.parametrize(
    ("initial_device", "extra", "expected_device", "expected_error"),
    [
        ("cpu", "--text_encoder_quantization=int8 --device cuda:0", "cuda:0", False),
        ("cuda:0", "--device=cpu --text_encoder_quantization int8", "cpu", True),
        ("cpu", "--text_encoder_quantization none", "cpu", False),
    ],
)
def test_cache_quantization_device_validation_uses_final_args(
    tmp_path: Path, initial_device: str, extra: str, expected_device: str, expected_error: bool
) -> None:
    config = _config(tmp_path)
    config.caching.device = initial_device
    config.caching.h3_text_encoder_quantization = "int8"
    config.caching.cache_text_extra_args = extra
    args = _parse(build_cache_text_cmd(config), "minimax_h3_cache_text_encoder_outputs.py", cache_parser)
    assert args.device == expected_device
    assert ("caching.device" in validate_cache_text_config(config)["field_errors"]) == expected_error


@pytest.mark.parametrize("route", ["cache", "inference"])
def test_supported_conditioner_option_prefixes_match_full_parser(route: str) -> None:
    parser = (cache_parser if route == "cache" else inference_parser)()
    for option, minimum in _H3_CONDITIONER_OPTION_PREFIXES[route].items():
        expected = parser._option_string_actions[option]
        for length in range(len(minimum), len(option) + 1):
            parsed = parser._parse_optional(option[:length])
            assert parsed is not None and parsed[0] is expected
        try:
            previous = parser._parse_optional(minimum[:-1])
        except SystemExit:
            continue  # The preceding prefix is ambiguous in the actual parser.
        assert previous is None or previous[0] is not expected


@pytest.mark.parametrize("route", ["cache", "inference"])
@pytest.mark.parametrize("extra", ["--h3_text_e=0", "--h3_text_encoder_blocks_to_strea=0", "--h3_text_e 0"])
def test_unique_stream_prefix_override_matches_full_parser(tmp_path: Path, route: str, extra: str) -> None:
    config = _config(tmp_path)
    config.caching.h3_text_encoder_blocks_to_stream = 20
    if route == "cache":
        config.caching.h3_text_encoder_quantization = "int8"
        config.caching.cache_text_extra_args = extra
        args = _parse(build_cache_text_cmd(config), "minimax_h3_cache_text_encoder_outputs.py", cache_parser)
        report = validate_cache_text_config(config)
        field = "caching.h3_text_encoder_blocks_to_stream"
    else:
        config.caching.h3_text_encoder_quantization = "nvfp4"
        config.inference.h3_text_encoder_quantization = "int8"
        config.inference.extra_args = extra
        args = _parse(build_inference_cmd(config), "minimax_h3_generate_video.py", inference_parser)
        report = validate_inference_config(config)
        field = "inference.h3_text_encoder_blocks_to_stream"
    assert (args.text_encoder_quantization, args.h3_text_encoder_blocks_to_stream) == ("int8", 0)
    assert field not in report["field_errors"]


@pytest.mark.parametrize("route", ["cache", "inference"])
def test_ambiguous_stream_prefix_does_not_override_conditioner(tmp_path: Path, route: str) -> None:
    config = _config(tmp_path)
    config.caching.h3_text_encoder_quantization = "int8"
    config.caching.h3_text_encoder_blocks_to_stream = 20
    if route == "cache":
        config.caching.cache_text_extra_args = "--h3_text=0"
        command = build_cache_text_cmd(config)
        script, parser = "minimax_h3_cache_text_encoder_outputs.py", cache_parser
        report = validate_cache_text_config(config)
        field = "caching.h3_text_encoder_blocks_to_stream"
    else:
        config.inference.extra_args = "--h3_text=0"
        command = build_inference_cmd(config)
        script, parser = "minimax_h3_generate_video.py", inference_parser
        report = validate_inference_config(config)
        field = "inference.h3_text_encoder_blocks_to_stream"
    with pytest.raises(SystemExit):
        _parse(command, script, parser)
    assert field in report["field_errors"]


@pytest.mark.parametrize("route", ["cache", "inference"])
def test_text_encoder_option_does_not_override_quantization(tmp_path: Path, route: str) -> None:
    config = _config(tmp_path)
    config.caching.h3_text_encoder_quantization = "int8"
    config.caching.h3_text_encoder_blocks_to_stream = 20
    if route == "cache":
        config.caching.cache_text_extra_args = "--text_encoder other.safetensors"
        args = _parse(build_cache_text_cmd(config), "minimax_h3_cache_text_encoder_outputs.py", cache_parser)
        report = validate_cache_text_config(config)
        field = "caching.h3_text_encoder_blocks_to_stream"
    else:
        config.inference.extra_args = "--text_encoder other.safetensors"
        args = _parse(build_inference_cmd(config), "minimax_h3_generate_video.py", inference_parser)
        report = validate_inference_config(config)
        field = "inference.h3_text_encoder_blocks_to_stream"
    assert args.text_encoder == Path("other.safetensors")
    assert args.text_encoder_quantization == "int8"
    assert field in report["field_errors"]


@pytest.mark.parametrize(
    ("route", "flag"), [("cache", "--h3_n"), ("cache", "--nv"), ("inference", "--h3_nv"), ("inference", "--n")]
)
def test_unique_scaled_mm_prefix_is_validated(tmp_path: Path, route: str, flag: str) -> None:
    config = _config(tmp_path)
    if route == "cache":
        config.caching.cache_text_extra_args = flag
        args = _parse(build_cache_text_cmd(config), "minimax_h3_cache_text_encoder_outputs.py", cache_parser)
        report = validate_cache_text_config(config)
        field = "caching.h3_nvfp4_scaled_mm"
    else:
        config.inference.extra_args = flag
        args = _parse(build_inference_cmd(config), "minimax_h3_generate_video.py", inference_parser)
        report = validate_inference_config(config)
        field = "inference.h3_nvfp4_scaled_mm"
    assert args.h3_nvfp4_scaled_mm is True
    assert field in report["field_errors"]


@pytest.mark.parametrize(("route", "extra"), [("cache", "--text_encoder_q=none"), ("inference", "--text_encoder_=none")])
def test_unique_quantization_prefix_matches_full_parser(tmp_path: Path, route: str, extra: str) -> None:
    config = _config(tmp_path)
    config.caching.h3_text_encoder_quantization = "int8"
    config.caching.h3_text_encoder_blocks_to_stream = 20
    if route == "cache":
        config.caching.cache_text_extra_args = extra
        args = _parse(build_cache_text_cmd(config), "minimax_h3_cache_text_encoder_outputs.py", cache_parser)
        report = validate_cache_text_config(config)
        field = "caching.h3_text_encoder_blocks_to_stream"
    else:
        config.inference.extra_args = extra
        args = _parse(build_inference_cmd(config), "minimax_h3_generate_video.py", inference_parser)
        report = validate_inference_config(config)
        field = "inference.h3_text_encoder_blocks_to_stream"
    assert args.text_encoder_quantization == "none"
    assert field not in report["field_errors"]


def test_unique_device_prefix_matches_cache_parser(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.caching.device = "cpu"
    config.caching.h3_text_encoder_quantization = "int8"
    config.caching.cache_text_extra_args = "--de=cuda:0"
    args = _parse(build_cache_text_cmd(config), "minimax_h3_cache_text_encoder_outputs.py", cache_parser)
    assert args.device == "cuda:0"
    assert "caching.device" not in validate_cache_text_config(config)["field_errors"]


@pytest.mark.parametrize(("route", "flag"), [("cache", "--n"), ("inference", "--h3_n")])
def test_ambiguous_scaled_mm_prefix_does_not_set_flag(tmp_path: Path, route: str, flag: str) -> None:
    config = _config(tmp_path)
    if route == "cache":
        config.caching.cache_text_extra_args = flag
        command = build_cache_text_cmd(config)
        script, parser = "minimax_h3_cache_text_encoder_outputs.py", cache_parser
        report = validate_cache_text_config(config)
        field = "caching.h3_nvfp4_scaled_mm"
    else:
        config.inference.extra_args = flag
        command = build_inference_cmd(config)
        script, parser = "minimax_h3_generate_video.py", inference_parser
        report = validate_inference_config(config)
        field = "inference.h3_nvfp4_scaled_mm"
    with pytest.raises(SystemExit):
        _parse(command, script, parser)
    assert field not in report["field_errors"]
