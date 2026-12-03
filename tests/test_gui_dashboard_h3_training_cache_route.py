from pathlib import Path

from musubi_tuner.gui_dashboard.command_builder import build_training_cmd
from musubi_tuner.gui_dashboard.project_schema import DatasetEntry, ProjectConfig
from musubi_tuner.gui_dashboard.validation import validate_training_config
from musubi_tuner.minimax_h3_train_network import create_parser


def test_training_typed_cache_route_and_extra_cli_precedence(tmp_path):
    cfg = ProjectConfig(project_dir=str(tmp_path))
    cfg.training.model_type = "minimax_h3"
    cfg.training.h3_training_mode = "ref2va"
    cfg.training.h3_model = "model.safetensors"
    cfg.training.network_dim = 16
    cfg.training.h3_reference_route = "qwen_image_only"
    cfg.caching.h3_task = "ref2va"
    cfg.caching.h3_reference_route = "qwen_image_only"
    cfg.dataset.datasets = [DatasetEntry(type="image", directory="images")]
    for raw, route, mismatch in (("", "qwen_image_only", False), ("--h3_reference_r text_only", "text_only", True)):
        cfg.training.extra_args = raw
        argv = build_training_cmd(cfg)
        start = next(index for index, value in enumerate(argv) if Path(value).name == "minimax_h3_train_network.py")
        assert create_parser().parse_args(argv[start + 1 :]).h3_reference_route == route
        report = validate_training_config(cfg)
        assert ("training.extra_args" in report["field_errors"]) == mismatch
