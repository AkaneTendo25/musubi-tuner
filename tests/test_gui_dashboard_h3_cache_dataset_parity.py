import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import toml
from PIL import Image
from pydantic import ValidationError

from musubi_tuner.dataset.image_video_dataset import ItemInfo
from musubi_tuner.gui_dashboard.command_builder import (
    build_cache_latents_cmd,
    build_cache_text_cmd,
    build_inference_cmd,
    build_training_cmd,
)
from musubi_tuner.gui_dashboard.project_schema import DatasetEntry, ProjectConfig
from musubi_tuner.gui_dashboard.toml_export import build_h3_dataset_toml_document
from musubi_tuner.gui_dashboard.validation import (
    _H3_CACHE_ROUTE_OPTION_PREFIXES,
    validate_cache_latents_config,
    validate_cache_text_config,
    validate_inference_config,
    validate_training_config,
)
from musubi_tuner.minimax_h3.dataset import H3DatasetAdapter, QWEN_CONTROL_FINGERPRINT_KEY, QWEN_CONTROL_ROLE
from musubi_tuner.minimax_h3.image_training import H3_ONE_FRAME_LATENT_FINGERPRINT_KEY
from musubi_tuner.minimax_h3_cache_latents import create_parser as latent_parser
from musubi_tuner.minimax_h3_cache_text_encoder_outputs import create_parser as text_parser
from musubi_tuner.minimax_h3_generate_video import create_parser as inference_parser
from musubi_tuner.minimax_h3_train_learned_context import create_parser as learned_parser
from musubi_tuner.minimax_h3_train_network import create_parser as training_parser


def config_at(tmp_path):
    config = ProjectConfig(project_dir=str(tmp_path))
    config.caching.h3_text_encoder = "qwen.safetensors"
    config.caching.h3_video_vae = "vae.safetensors"
    config.training.h3_model = "h3.safetensors"
    config.training.network_dim = 16
    config.inference.h3_model = "h3.safetensors"
    config.inference.prompt = "scene"
    return config


def parsed_command(command, script, parser):
    index = next(i for i, value in enumerate(command) if value.endswith(script))
    return parser().parse_args(command[index + 1 :])


@pytest.mark.parametrize(
    "route,factory",
    [
        ("cache", text_parser),
        ("latent", latent_parser),
        ("training", training_parser),
        ("training", learned_parser),
        ("inference", inference_parser),
    ],
)
def test_real_parser_unique_prefixes(route, factory):
    parser = factory()
    for full, minimum in _H3_CACHE_ROUTE_OPTION_PREFIXES[route].items():
        target = parser._option_string_actions[full]
        for length in range(3, len(full) + 1):
            prefix = full[:length]
            matches = (
                [parser._option_string_actions[prefix]]
                if prefix in parser._option_string_actions
                else [item[0] for item in parser._get_option_tuples(prefix)]
            )
            assert (len(matches) == 1 and matches[0] is target) == (length >= len(minimum)), (route, full, prefix)


@pytest.mark.parametrize(
    "task,one_frame,teacher,route,keyframes,image_mode,valid",
    [
        ("t2va", False, "first,last", "dual", "", "none", True),
        ("t2va", True, "subject_ref", "dual", "", "none", True),
        ("t2va", True, "ref", "dual", "", "none", False),
        ("fl2va", False, "ref", "dual", "", "none", False),
        ("t2va", False, "ref", "dual", "first", "none", False),
        ("ref2va", False, "", "qwen_image_only", "", "none", True),
        ("fl2va", True, "", "dit_latent_only", "", "none", True),
        ("fl2va", False, "", "text_only", "", "none", False),
        ("fl2va", True, "", "text_only", "", "first", False),
    ],
)
def test_text_choices_and_semantic_validation(tmp_path, task, one_frame, teacher, route, keyframes, image_mode, valid):
    config = config_at(tmp_path)
    c = config.caching
    c.h3_task, c.h3_one_frame, c.h3_teacher_conditions = task, one_frame, teacher
    c.h3_reference_route, c.h3_keyframe_visuals, c.h3_image_mode = route, keyframes, image_mode
    args = parsed_command(build_cache_text_cmd(config), "minimax_h3_cache_text_encoder_outputs.py", text_parser)
    assert (args.task, args.one_frame, args.teacher_conditions, args.h3_reference_route) == (
        task,
        one_frame,
        teacher or None,
        route,
    )
    relevant = {"caching.h3_teacher_conditions", "caching.h3_reference_route", "caching.h3_image_mode", "caching.h3_one_frame"}
    assert (not relevant.intersection(validate_cache_text_config(config)["field_errors"])) is valid


def test_trailing_flags_and_dop_validation_use_effective_parser_values(tmp_path):
    config = config_at(tmp_path)
    c = config.caching
    c.h3_task = "fl2va"
    c.h3_teacher_conditions = "ref"
    c.cache_text_extra_args = "--ta t2va --tea subject_ref"
    args = parsed_command(build_cache_text_cmd(config), "minimax_h3_cache_text_encoder_outputs.py", text_parser)
    assert (args.task, args.teacher_conditions) == ("t2va", "subject_ref")
    assert "caching.h3_teacher_conditions" not in validate_cache_text_config(config)["field_errors"]
    c.cache_text_extra_args = "--ta fl2va"
    assert "caching.h3_teacher_conditions" in validate_cache_text_config(config)["field_errors"]
    c.h3_teacher_conditions = ""
    c.h3_dop_caption_mode = "bare"
    c.h3_dop_trigger = "name"
    c.h3_dop_class_prompt = "person"
    args = parsed_command(build_cache_text_cmd(config), "minimax_h3_cache_text_encoder_outputs.py", text_parser)
    assert args.h3_dop_caption_mode == "bare" and args.h3_dop_class_prompt == ""
    assert "caching.h3_dop_caption_mode" in validate_cache_text_config(config)["field_errors"]
    c.h3_dop_class_prompt = ""
    assert "caching.h3_dop_caption_mode" not in validate_cache_text_config(config)["field_errors"]
    c.cache_text_extra_args = "--h3_dop_cl person"
    assert "caching.h3_dop_caption_mode" in validate_cache_text_config(config)["field_errors"]
    c.cache_text_extra_args = "--h3_dop_cl ''"
    assert "caching.h3_dop_caption_mode" not in validate_cache_text_config(config)["field_errors"]


@pytest.mark.parametrize("kind", ["latent", "text"])
def test_image_controls_match_cache_parsers_and_effective_overrides(tmp_path, kind):
    config = config_at(tmp_path)
    c = config.caching
    c.h3_task, c.h3_image_mode, c.h3_image_frame_count = "fl2va", "first", 22
    c.h3_reference_image_size_mode, c.h3_reference_image_max_pixels = "target_area", 131072
    if kind == "latent":
        build, script, parser, validate = (
            build_cache_latents_cmd,
            "minimax_h3_cache_latents.py",
            latent_parser,
            validate_cache_latents_config,
        )
        c.cache_latents_extra_args = "--reference_image_si short_edge --reference_image_m 0"
    else:
        build, script, parser, validate = (
            build_cache_text_cmd,
            "minimax_h3_cache_text_encoder_outputs.py",
            text_parser,
            validate_cache_text_config,
        )
        c.cache_text_extra_args = "--reference_image_si short_edge --reference_image_m 0"
    args = parsed_command(build(config), script, parser)
    assert (args.h3_image_mode, args.h3_image_frame_count) == ("first", 22)
    assert (args.reference_image_size_mode, args.reference_image_max_pixels) == ("short_edge", 0)
    assert "caching.h3_reference_image_max_pixels" not in validate(config)["field_errors"]
    if kind == "latent":
        c.cache_latents_extra_args = "--reference_image_si short_edge"
    else:
        c.cache_text_extra_args = "--reference_image_si short_edge"
    assert "caching.h3_reference_image_max_pixels" in validate(config)["field_errors"]


def test_latent_frame_count_checks_last_override(tmp_path):
    config = config_at(tmp_path)
    config.caching.h3_image_frame_count = 3
    config.caching.cache_latents_extra_args = "--h3_image_f 22"
    args = parsed_command(build_cache_latents_cmd(config), "minimax_h3_cache_latents.py", latent_parser)
    assert args.h3_image_frame_count == 22
    assert "caching.h3_image_frame_count" not in validate_cache_latents_config(config)["field_errors"]
    config.caching.cache_latents_extra_args = "--h3_image_f 3"
    assert "caching.h3_image_frame_count" in validate_cache_latents_config(config)["field_errors"]


def test_persistence_defaults_and_choices():
    old = ProjectConfig().model_dump()
    old["caching"].pop("h3_teacher_conditions")
    old["caching"].pop("h3_reference_route")
    restored = ProjectConfig.model_validate(old)
    assert (restored.caching.h3_teacher_conditions, restored.caching.h3_reference_route) == ("", "dual")
    restored.caching.h3_teacher_conditions = "subject_ref"
    restored.caching.h3_reference_route = "text_only"
    restored.dataset.datasets = [DatasetEntry(type="image", fp_1f_target_indices=[-4, 8], qwen_control_directory="controls")]
    roundtrip = ProjectConfig.model_validate_json(restored.model_dump_json())
    assert roundtrip.caching.h3_teacher_conditions == "subject_ref"
    assert roundtrip.caching.h3_reference_route == "text_only"
    assert roundtrip.dataset.datasets[0].fp_1f_target_indices == [-4, 8]
    assert roundtrip.dataset.datasets[0].qwen_control_directory == "controls"
    for invalid in ([True], ["1"], [None], [1.5]):
        with pytest.raises(ValidationError):
            DatasetEntry(fp_1f_target_indices=invalid)


def test_training_route_mismatch_errors_inference_mismatch_warns(tmp_path):
    config = config_at(tmp_path)
    config.caching.h3_task = "ref2va"
    config.caching.h3_reference_route = "qwen_image_only"
    config.training.h3_training_mode = "ref2va"
    config.dataset.datasets = [DatasetEntry(type="image", directory="images")]
    assert "training.extra_args" in validate_training_config(config)["field_errors"]
    config.training.extra_args = "--h3_reference_r qwen_image_only"
    args = parsed_command(build_training_cmd(config), "minimax_h3_train_network.py", training_parser)
    assert args.h3_reference_route == "qwen_image_only"
    assert "training.extra_args" not in validate_training_config(config)["field_errors"]
    config.caching.cache_text_extra_args = "--h3_r text_only"
    assert "training.extra_args" in validate_training_config(config)["field_errors"]
    config.inference.lora_weight = "adapter.safetensors"
    report = validate_inference_config(config)
    assert "inference.extra_args" not in report["field_errors"]
    assert any("reference route" in issue["message"] for issue in report["warnings"])
    config.inference.extra_args = "--h3_reference_r text_only"
    args = parsed_command(build_inference_cmd(config), "minimax_h3_generate_video.py", inference_parser)
    assert args.h3_reference_route == "text_only"
    assert not any("reference route" in issue["message"] for issue in validate_inference_config(config)["warnings"])


def test_training_uses_effective_cache_task_and_one_frame(tmp_path):
    config = config_at(tmp_path)
    config.caching.h3_task = "t2va"
    config.caching.cache_text_extra_args = "--ta ref2va"
    config.training.h3_training_mode = "ref2va"
    config.dataset.datasets = [DatasetEntry(type="image", directory="images")]
    cache_args = parsed_command(build_cache_text_cmd(config), "minimax_h3_cache_text_encoder_outputs.py", text_parser)
    train_args = parsed_command(build_training_cmd(config), "minimax_h3_train_network.py", training_parser)
    assert cache_args.task == train_args.h3_training_mode == "ref2va"
    assert "caching.h3_task" not in validate_training_config(config)["field_errors"]
    config.caching.cache_text_extra_args = "--ta fl2va"
    config.training.extra_args = "--h3_traini fl2va --on"
    config.dataset.datasets[0].fp_1f_clean_indices = [-3]
    config.dataset.datasets[0].fp_1f_target_indices = [-2, 0, 2]
    config.dataset.datasets[0].multiple_target = True
    train_args = parsed_command(build_training_cmd(config), "minimax_h3_train_network.py", training_parser)
    report = validate_training_config(config)
    assert train_args.one_frame and train_args.h3_training_mode == "fl2va"
    assert "training.h3_one_frame" not in report["field_errors"]
    assert "dataset.datasets[0].fp_1f_target_indices" not in report["field_errors"]
    assert "caching.h3_task" not in report["field_errors"]
    assert "dataset.datasets" not in report["field_errors"]


@pytest.mark.parametrize("has_gui_dataset", [False, True])
def test_external_dataset_override_skips_gui_cache_identity(tmp_path, has_gui_dataset):
    config = config_at(tmp_path)
    config.caching.h3_task = "ref2va"
    config.caching.h3_reference_route = "qwen_image_only"
    config.training.extra_args = "--datas external.toml"
    if has_gui_dataset:
        config.dataset.datasets = [DatasetEntry(type="image", directory="images", fp_1f_clean_indices=[1])]
    args = parsed_command(build_training_cmd(config), "minimax_h3_train_network.py", training_parser)
    assert args.dataset_config == Path("external.toml")
    report = validate_training_config(config)
    assert "training.extra_args" not in report["field_errors"]
    assert "training.h3_one_frame" not in report["field_errors"]
    assert "caching.h3_task" not in report["field_errors"]
    assert "dataset.datasets" not in report["field_errors"]


def _slot_config(tmp_path):
    config = config_at(tmp_path)
    targets, controls = tmp_path / "targets", tmp_path / "qwen"
    targets.mkdir()
    controls.mkdir()
    for name in ("sample.png", "sample_1.png", "sample_2.png"):
        Image.new("RGB", (64, 64)).save(targets / name)
    (targets / "sample.txt").write_text("caption", encoding="utf-8")
    Image.new("RGB", (64, 64)).save(controls / "sample.png")
    config.dataset.datasets = [
        DatasetEntry(
            type="image",
            directory=str(targets),
            cache_directory=str(tmp_path / "cache"),
            fp_1f_target_indices=[-2, 0, 2],
            multiple_target=True,
            qwen_control_directory=str(controls),
        )
    ]
    config.caching.h3_task = "fl2va"
    config.caching.h3_one_frame = True
    config.training.h3_training_mode = "fl2va"
    config.training.h3_one_frame = True
    return config, targets / "sample.png"


@pytest.mark.parametrize("kind", ["train", "latent", "text"])
def test_generated_dataset_toml_is_read_by_adapter(tmp_path, kind):
    config, target = _slot_config(tmp_path)
    builders = {
        "train": (build_training_cmd, "minimax_h3_train_network.py", training_parser),
        "latent": (build_cache_latents_cmd, "minimax_h3_cache_latents.py", latent_parser),
        "text": (build_cache_text_cmd, "minimax_h3_cache_text_encoder_outputs.py", text_parser),
    }
    builder, script, parser = builders[kind]
    args = parsed_command(builder(config), script, parser)
    document = toml.loads(Path(args.dataset_config).read_text(encoding="utf-8"))
    adapter = H3DatasetAdapter(document, args)
    assert adapter.one_frame_target_slot_layouts() == ((-2, 0, 2),)
    item = ItemInfo(str(target), "caption", (64, 64), (64, 64), content=[np.zeros((64, 64, 3), dtype=np.uint8)] * 3)
    assets = adapter.attach(item, decode_one_frame_controls=False)
    assert [asset.role for asset in assets] == ["target", QWEN_CONTROL_ROLE]
    assert item.h3_one_frame_target_indices == (-2, 0, 2)
    assert QWEN_CONTROL_FINGERPRINT_KEY in item.h3_cache_metadata
    del document["datasets"][0]["qwen_control_directory"]
    plain = ItemInfo(str(target), "caption", (64, 64), (64, 64), content=[np.zeros((64, 64, 3), dtype=np.uint8)] * 3)
    assert [asset.role for asset in H3DatasetAdapter(document, args).attach(plain, decode_one_frame_controls=False)] == ["target"]
    assert (
        item.h3_cache_metadata[H3_ONE_FRAME_LATENT_FINGERPRINT_KEY] == plain.h3_cache_metadata[H3_ONE_FRAME_LATENT_FINGERPRINT_KEY]
    )


def test_dataset_slots_validation_and_signed_controls(tmp_path):
    config, _ = _slot_config(tmp_path)
    row = config.dataset.datasets[0]
    row.fp_1f_clean_indices = [-3]
    row.source_image_directory = str(tmp_path / "source")
    assert "dataset.datasets[0].fp_1f_clean_indices" not in validate_cache_latents_config(config)["field_errors"]
    for slots, scalar, multiple in [([], None, True), ([-2, 0, 2], 0, True), ([-2, -2], None, True), ([-2, 2], None, False)]:
        row.fp_1f_target_indices, row.fp_1f_target_index, row.multiple_target = slots, scalar, multiple
        assert "dataset.datasets[0].fp_1f_target_indices" in validate_cache_latents_config(config)["field_errors"]


def test_adapter_rejects_directory_and_jsonl_qwen_controls(tmp_path):
    target, qwen = tmp_path / "target.mp4", tmp_path / "pose"
    target.write_bytes(b"video")
    qwen.mkdir()
    (qwen / "target.png").write_bytes(b"image")
    manifest = tmp_path / "video.jsonl"
    manifest.write_text(
        json.dumps({"video_path": str(target), "caption": "x", "qwen_control_path": str(qwen / "target.png")}), encoding="utf-8"
    )
    config = config_at(tmp_path)
    config.dataset.datasets = [
        DatasetEntry(type="video", directory="", jsonl_file=str(manifest), target_frames=22, qwen_control_directory=str(qwen))
    ]
    document = build_h3_dataset_toml_document(config, include_training=True, include_validation=False)
    with pytest.raises(ValueError, match="qwen_control_directory or the JSONL"):
        H3DatasetAdapter(document, Namespace())
