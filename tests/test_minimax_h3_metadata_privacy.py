import json

from musubi_tuner.minimax_h3.crepa import H3CREPAConfig
from musubi_tuner.minimax_h3_train_network import (
    MiniMaxH3NetworkTrainer,
    _metadata_path_name,
    _sanitize_crepa_metadata_json,
    create_parser,
)


def _base_args(*extra: str):
    return create_parser().parse_args(
        [
            "--dit",
            "dit.safetensors",
            "--dataset_config",
            "dataset.toml",
            "--output_dir",
            "out",
            "--output_name",
            "demo",
            *extra,
        ]
    )


def test_metadata_path_name_strips_posix_and_windows_directories():
    assert _metadata_path_name(None) == "none"
    assert _metadata_path_name("") == "none"
    assert _metadata_path_name("none") == "none"
    assert _metadata_path_name("/") == "none"
    assert _metadata_path_name("C:\\") == "none"
    assert _metadata_path_name("/home/alice/private/adapters/fl2va_adapter.safetensors") == "fl2va_adapter.safetensors"
    assert _metadata_path_name(r"C:\Users\alice\Desktop\secret\fl2va_adapter.safetensors") == "fl2va_adapter.safetensors"
    assert _metadata_path_name("~/runs/exp1/teacher.toml/") == "teacher.toml"
    assert _metadata_path_name("plain_filename.safetensors") == "plain_filename.safetensors"


def test_extra_metadata_never_leaks_local_paths_for_h3_flags():
    trainer = MiniMaxH3NetworkTrainer()
    args = _base_args()
    args.h3_overlay_weights = r"C:\Users\alice\private\adapters\training_adapter.safetensors"
    args.h3_measured_variance_weighting = "/home/alice/secret/curves/g_curve.json"
    args.h3_rollout_teacher_config = "/data/users/alice/configs/teacher_priv.toml"
    args.h3_two_teacher_weights = r"D:\private\alice\concept_teacher.safetensors"
    trainer._crepa_config = H3CREPAConfig(
        mode="dino",
        dino_model=r"C:\Users\alice\models\dinov2-base",
        weight=0.1,
    )

    metadata = trainer.extra_metadata(args)
    assert metadata["ss_h3_overlay_weights"] == "training_adapter.safetensors"
    assert metadata["ss_h3_measured_variance_weighting"] == "g_curve.json"
    assert metadata["ss_h3_rollout_teacher"] == "teacher_priv.toml"
    assert metadata["ss_h3_two_teacher_weights"] == "concept_teacher.safetensors"

    crepa_payload = json.loads(metadata["ss_h3_crepa"])
    assert crepa_payload["dino_model"] == "dinov2-base"

    for key, val in metadata.items():
        assert "alice" not in val, f"Local username leaked in {key}: {val!r}"
        assert "Users" not in val and "/home/" not in val and "/data/" not in val, f"Local path leaked in {key}: {val!r}"
        assert "\\" not in val, f"Windows separator leaked in {key}: {val!r}"


def test_sanitize_crepa_metadata_preserves_hf_repo_id_and_strips_local_paths():
    hf_cfg = H3CREPAConfig(mode="dino", dino_model="facebook/dinov2-base", weight=0.1)
    assert json.loads(_sanitize_crepa_metadata_json(hf_cfg))["dino_model"] == "facebook/dinov2-base"

    posix_cfg = H3CREPAConfig(mode="dino", dino_model="/models/private/dinov2-large/", weight=0.1)
    assert json.loads(_sanitize_crepa_metadata_json(posix_cfg))["dino_model"] == "dinov2-large"

    rel_cfg = H3CREPAConfig(mode="dino", dino_model="./local_cache/dinov2-small", weight=0.1)
    assert json.loads(_sanitize_crepa_metadata_json(rel_cfg))["dino_model"] == "dinov2-small"

    assert _sanitize_crepa_metadata_json(None) == "disabled"
