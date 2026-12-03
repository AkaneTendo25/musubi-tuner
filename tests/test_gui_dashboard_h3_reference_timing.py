from pathlib import Path

import pytest

from musubi_tuner.gui_dashboard.command_builder import build_inference_cmd, build_training_cmd
from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.gui_dashboard.validation import (
    _H3_REFERENCE_TIMING_OPTION_PREFIXES,
    _h3_reference_timing_extra_args,
    validate_inference_config,
    validate_training_config,
)
from musubi_tuner.minimax_h3_generate_video import create_parser as inference_parser
from musubi_tuner.minimax_h3_train_learned_context import create_parser as learned_context_parser
from musubi_tuner.minimax_h3_train_network import create_parser as training_parser


def _config(tmp_path: Path) -> ProjectConfig:
    config = ProjectConfig(project_dir=str(tmp_path))
    config.training.model_type = "minimax_h3"
    config.training.h3_model = "h3.safetensors"
    config.training.network_dim = 16
    config.inference.model_type = "minimax_h3"
    config.inference.h3_model = "h3.safetensors"
    config.inference.prompt = "scene"
    return config


def _route(config, route, fps, stride, extra):
    if route == "inference":
        section = config.inference
        section.h3_reference_video_fps = fps
        section.h3_reference_video_stride_rope = stride
        section.extra_args = extra
        command = build_inference_cmd(config)
        parser, script = inference_parser(), "minimax_h3_generate_video.py"
        report = validate_inference_config(config)
        field = "inference.h3_reference_video_fps"
    else:
        section = config.training
        section.reference_video_fps = fps
        section.h3_reference_video_stride_rope = stride
        section.extra_args = extra
        if route == "learned_context":
            section.h3_training_type = "learned_context"
            parser, script = learned_context_parser(), "minimax_h3_train_learned_context.py"
        else:
            parser, script = training_parser(), "minimax_h3_train_network.py"
        command = build_training_cmd(config)
        report = validate_training_config(config)
        field = "training.reference_video_fps"
    index = next(i for i, value in enumerate(command) if value.endswith(script))
    return parser, command[index + 1 :], report, field


@pytest.mark.parametrize("route", ["training", "learned_context", "inference"])
@pytest.mark.parametrize(
    "fps,stride,extra,expected_fps,expected_stride,valid",
    [
        (0.0, False, "", 0.0, False, True),
        (0.0, True, "--reference_video_fps=2", 2.0, True, True),
        (0.0, True, "--reference_video_f 2.5", 2.5, True, True),
        (2.0, True, "--reference_video_fps=0", 0.0, True, False),
        (2.0, False, "--reference_video_f 0 --h3_reference_v", 0.0, True, False),
        (0.0, False, "--h3_reference_video_stride_rope", 0.0, True, False),
        (-1.0, True, "--reference_video_fps 3", 3.0, True, True),
        (0.0, True, "--reference_video_fps 2 --reference_video_fps=0 --reference_video_fps 3", 3.0, True, True),
        (0.0, True, "'--reference_video_fps=2'", 2.0, True, True),
        (2.0, False, "--reference_video_fps nan", float("nan"), False, False),
    ],
)
def test_extra_flags_match_real_parser(tmp_path, route, fps, stride, extra, expected_fps, expected_stride, valid):
    config = _config(tmp_path)
    parser, argv, report, field = _route(config, route, fps, stride, extra)
    parsed = parser.parse_args(argv)
    if expected_fps != expected_fps:
        assert parsed.reference_video_fps != parsed.reference_video_fps
    else:
        assert parsed.reference_video_fps == expected_fps
    assert parsed.h3_reference_video_stride_rope is expected_stride
    assert (field not in report["field_errors"]) is valid


@pytest.mark.parametrize("route", ["training", "learned_context", "inference"])
@pytest.mark.parametrize("extra", ["--reference_video_fps nope", "--reference_video_fps", "--h3_reference_v=false"])
def test_malformed_timing_overrides_fail_validation_and_real_parser(tmp_path, route, extra):
    config = _config(tmp_path)
    parser, argv, report, _ = _route(config, route, 2.0, False, extra)
    with pytest.raises(SystemExit):
        parser.parse_args(argv)
    field = "inference.extra_args" if route == "inference" else "training.extra_args"
    assert field in report["field_errors"]


@pytest.mark.parametrize(
    "route,parser_factory", [("training", training_parser), ("training", learned_context_parser), ("inference", inference_parser)]
)
def test_recorded_unambiguous_prefixes_match_actual_parser(route, parser_factory):
    parser = parser_factory()
    for full, minimum in _H3_REFERENCE_TIMING_OPTION_PREFIXES[route].items():
        target = parser._option_string_actions[full]
        for length in range(3, len(full) + 1):
            prefix = full[:length]
            if prefix in parser._option_string_actions:
                matches = [parser._option_string_actions[prefix]]
            else:
                matches = [item[0] for item in parser._get_option_tuples(prefix)]
            actual = len(matches) == 1 and matches[0] is target
            modeled = len(prefix) >= len(minimum)
            assert actual == modeled, (route, full, prefix)


def test_separator_and_ambiguous_prefixes_are_not_treated_as_overrides():
    for extra in ("-- --reference_video_fps=2", "--reference_video_ 2", "--reference_video_fps_extra=2"):
        fps, stride, error = _h3_reference_timing_extra_args(extra, 0.0, True, route="training")
        assert fps == 0.0 and stride is True and error is None


@pytest.mark.parametrize("route", ["training", "inference"])
def test_legacy_presets_without_new_fields_keep_defaults(tmp_path, route):
    saved = _config(tmp_path).model_dump()
    saved["training"].pop("h3_reference_video_stride_rope")
    saved["inference"].pop("h3_reference_video_fps")
    saved["inference"].pop("h3_reference_video_stride_rope")
    config = ProjectConfig.model_validate(saved)
    assert config.training.h3_reference_video_stride_rope is False
    assert config.inference.h3_reference_video_fps == 0.0 and config.inference.h3_reference_video_stride_rope is False
    parser, argv, report, field = _route(config, route, 0.0, False, "")
    parsed = parser.parse_args(argv)
    assert parsed.reference_video_fps == 0.0 and parsed.h3_reference_video_stride_rope is False
    assert field not in report["field_errors"]
