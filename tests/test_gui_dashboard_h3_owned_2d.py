from pathlib import Path

import pytest

from musubi_tuner.gui_dashboard.command_builder import build_slider_training_cmd, build_training_cmd
from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.gui_dashboard.validation import validate_slider_config, validate_training_config


@pytest.mark.parametrize("training_type", ["lora", "slider"])
def test_owned_2d_project_persistence_and_command(tmp_path: Path, training_type: str) -> None:
    config = ProjectConfig(project_dir=str(tmp_path))
    config.training.h3_training_type = training_type
    build = build_slider_training_cmd if training_type == "slider" else build_training_cmd

    assert config.training.h3_lora_owned_2d is False
    assert "--h3_lora_owned_2d" not in build(config)
    old_project = config.model_dump()
    old_project["training"].pop("h3_lora_owned_2d")
    assert ProjectConfig.model_validate(old_project).training.h3_lora_owned_2d is False

    config.training.h3_lora_owned_2d = True
    config.training.network_weights = "adapter.safetensors"
    config.training.dim_from_weights = True
    project_path = tmp_path / "project.json"
    config.save(project_path)
    restored = ProjectConfig.load(project_path)
    assert restored.training.h3_lora_owned_2d is True
    command = build(restored)
    assert command.count("--h3_lora_owned_2d") == 1
    assert {"--network_weights", "--dim_from_weights"}.issubset(command)

    restored.training.h3_lora_owned_2d = False
    restored.save(project_path)
    assert "--h3_lora_owned_2d" not in build(ProjectConfig.load(project_path))


@pytest.mark.parametrize("training_type", ["lora", "slider"])
@pytest.mark.parametrize(
    ("network_args", "conflict"),
    [
        ("sds=True", True),
        ("sds=1", True),
        ('"sds=TRUE"', True),
        ("sds=True sds=False", False),
        ("sds=False sds=1", True),
        ("sds=0", False),
        ("SDS=True", False),
    ],
)
def test_owned_2d_validates_effective_sds_arg(training_type: str, network_args: str, conflict: bool) -> None:
    config = ProjectConfig()
    config.training.h3_training_type = training_type
    config.training.h3_lora_owned_2d = True
    config.training.network_args = network_args
    validate = validate_slider_config if training_type == "slider" else validate_training_config
    assert ("training.h3_lora_owned_2d" in validate(config)["field_errors"]) is conflict
    config.training.h3_lora_owned_2d = False
    assert "training.h3_lora_owned_2d" not in validate(config)["field_errors"]


@pytest.mark.parametrize("training_type", ["lora", "slider"])
@pytest.mark.parametrize(
    ("network_args", "extra_args", "conflict"),
    [
        ("sds=False", "--network_args sds=True", True),
        ("sds=True", "--network_args sds=False", False),
        ("sds=False", "--network_args=sds=True", True),
        ("sds=True", "--network_args=sds=False", False),
        ("sds=False", "--network_ar=sds=True", True),
        ("sds=True", "--network_arg sds=False", False),
        ("sds=True", "--network_args rank_dropout=0.1", False),
        ("sds=False", "--network_args sds=True sds=False", False),
        ("sds=False", "--network_args sds=False sds=1", True),
        ("sds=False", "--network_args sds=True --network_args=sds=0", False),
        ("sds=True", "--network_args SDS=True", False),
        ("sds=True", "--network_args", False),
    ],
)
def test_owned_2d_extra_args_follow_trainer_parser(
    tmp_path: Path, training_type: str, network_args: str, extra_args: str, conflict: bool
) -> None:
    from musubi_tuner.minimax_h3_train_network import create_parser as network_parser
    from musubi_tuner.minimax_h3_train_slider import create_parser as slider_parser

    config = ProjectConfig(project_dir=str(tmp_path))
    config.training.h3_training_type = training_type
    config.training.h3_lora_owned_2d = True
    config.training.network_args = network_args
    config.training.extra_args = extra_args
    build = build_slider_training_cmd if training_type == "slider" else build_training_cmd
    validate = validate_slider_config if training_type == "slider" else validate_training_config
    parser = slider_parser() if training_type == "slider" else network_parser()
    command = build(config)
    script_index = next(i for i, value in enumerate(command) if Path(value).name.startswith("minimax_h3_train_"))
    parsed = parser.parse_args(command[script_index + 1 :])
    parsed_kwargs = dict(item.split("=", 1) for item in parsed.network_args or [])
    assert (parsed_kwargs.get("sds", "false").lower() in ("true", "1")) is conflict
    assert ("training.h3_lora_owned_2d" in validate(config)["field_errors"]) is conflict


@pytest.mark.parametrize("training_type", ["lora", "slider"])
@pytest.mark.parametrize(
    "extra_args", ['--network_args="unclosed', "--network_args=sds=True=bad", "--unknown --network_args", "--network_a=sds=True"]
)
def test_owned_2d_validation_handles_malformed_extra_args(training_type: str, extra_args: str) -> None:
    config = ProjectConfig()
    config.training.h3_training_type = training_type
    config.training.h3_lora_owned_2d = True
    config.training.extra_args = extra_args
    validate = validate_slider_config if training_type == "slider" else validate_training_config
    assert "training.h3_lora_owned_2d" not in validate(config)["field_errors"]


def test_owned_2d_rejects_learned_context_but_accepts_fallback_settings() -> None:
    config = ProjectConfig()
    config.training.h3_lora_owned_2d = True
    config.training.h3_training_type = "learned_context"
    assert "training.h3_lora_owned_2d" in validate_training_config(config)["field_errors"]

    config.training.h3_training_type = "lora"
    config.training.network_dropout = 0.1
    config.training.network_args = "nora=True"
    config.training.compile = True
    config.training.fp8_base = True
    assert "training.h3_lora_owned_2d" not in validate_training_config(config)["field_errors"]


def test_owned_2d_control_can_be_cleared_after_switching_training_method() -> None:
    source = (Path(__file__).parents[1] / "src/musubi_tuner/gui_dashboard/frontend/src/routes/training/+page.svelte").read_text(
        encoding="utf-8"
    )
    assert 'fieldPath="training.h3_lora_owned_2d"' in source
    assert "update('h3_lora_owned_2d', e.target.checked)" in source
    assert "t.h3_training_type === 'learned_context' && !t.h3_lora_owned_2d" in source
