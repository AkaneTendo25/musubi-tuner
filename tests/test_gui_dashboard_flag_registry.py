"""Check H3 controls against the web-safe parsers, schema and project API."""

import json
import subprocess
import sys

from fastapi import FastAPI
from fastapi.testclient import TestClient

from musubi_tuner.gui_dashboard.h3_flag_registry import get_h3_metadata, H3_PRESETS
from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.gui_dashboard.routers.projects import router
from musubi_tuner.gui_dashboard.validation import validate_process_config
from musubi_tuner.minimax_h3 import parsers


def test_registry_covers_schema_and_cli():
    metadata = get_h3_metadata()
    assert json.loads(json.dumps(metadata)) == metadata
    assert metadata["tiers"] == ["basic", "advanced", "research"]
    flags = metadata["flags"]
    assert {f["tier"] for f in flags} == set(metadata["tiers"])
    keys = {(f["surface"], f["field"]) for f in flags}
    assert len(keys) == len(flags)
    options = {
        "training": set(parsers.create_network_parser()._option_string_actions)
        | set(parsers.create_learned_context_parser()._option_string_actions),
        "full_finetune": set(parsers.create_fft_parser()._option_string_actions),
        "inference": set(parsers.create_inference_parser()._option_string_actions),
        # Latent-only options from the public inventory. The latent parser itself imports torch.
        "caching": set(parsers.create_text_cache_parser()._option_string_actions)
        | {
            "--console_num_images",
            "--latent_cache_dtype",
            "--debug_mode",
            "--vae_dtype",
            "--audio_vae",
            "--console_width",
            "--disable_cudnn_backend",
            "--vae",
            "--h3_loss_mask_pooling",
            "--console_back",
        },
    }
    config = ProjectConfig()
    for surface in options:
        section = "h3_full_finetune" if surface == "full_finetune" else surface
        fields = type(getattr(config, section)).model_fields
        required = {name for name in fields if name.startswith("h3_") or surface == "full_finetune"}
        assert required <= {name for s, name in keys if s == surface}
    for f in flags:
        surface = f["surface"]
        section = "h3_full_finetune" if surface == "full_finetune" else surface
        assert f["config_section"] == section
        assert f["field"] in type(getattr(config, section)).model_fields
        assert f["section"] in metadata["sections"] and f["label"].strip() and f["hint"].strip()
        assert f["cli_flag"] in options[surface] | {""}
        assert set(f.get("cli_flags", [])) <= options[surface]
        assert f["preset_groups"] == [p["id"] for p in H3_PRESETS if f["field"] in p["patch"].get(section, {})]
    assert {f["section"] for f in flags} == set(metadata["sections"])


def test_training_visibility():
    fields = {f["field"]: f for f in get_h3_metadata()["flags"] if f["surface"] == "training"}
    basic = {key for key, f in fields.items() if f["tier"] == "basic"}
    assert 12 <= len(basic) <= 18
    assert (
        set(
            """h3_training_type h3_training_mode h3_model dataset_config network_dim network_alpha learning_rate
    max_train_epochs max_train_steps gradient_accumulation_steps output_dir output_name save_every_n_steps save_every_n_epochs
    sample_every_n_steps sample_every_n_epochs""".split()
        )
        <= basic
    )
    assert fields["h3_model"]["cli_flag"] == "--dit"
    assert fields["h3_nan_guard"]["cli_flag"] == "--no_h3_nan_guard"
    for field in (
        "optimizer_type",
        "lr_scheduler",
        "blocks_to_swap",
        "gradient_checkpointing",
        "resume",
        "sample_prompts",
        "save_precision",
    ):
        assert fields[field]["tier"] == "advanced"
    for field in (
        "network_args",
        "network_weights",
        "dim_from_weights",
        "h3_timestep_focus_probability",
        "dynamo_backend",
        "extra_args",
        "h3_convrot_int8",
        "h3_rollout_steps",
        "h3_lora_lr_multipliers",
    ):
        assert fields[field]["tier"] == "research"


def test_presets_apply_and_validate(tmp_path):
    assert len(H3_PRESETS) == 5
    assert {p["id"] for p in H3_PRESETS} == {
        "lossless_bf16_5090",
        "fast_mixed_5090",
        "lora_nvfp4",
        "fl2va_adapter",
        "ref2va_omni",
    }
    by_id = {p["id"]: p for p in H3_PRESETS}
    for preset in H3_PRESETS:
        assert preset["label"] and preset["description"]
        surface = preset["target_surface"]
        assert surface in {"training", "full_finetune"}
        data = ProjectConfig(project_dir=str(tmp_path)).model_dump()
        for section, patch in preset["patch"].items():
            assert patch and patch.keys() <= data[section].keys()
            data[section].update(patch)
        config = ProjectConfig.model_validate(data)
        target = config.h3_full_finetune if surface == "full_finetune" else config.training
        assert target.h3_training_mode == config.caching.h3_task
        if surface == "full_finetune":
            assert config.full_finetune.backend == "minimax_h3" and target.full_bf16
        else:
            assert target.h3_training_type == "lora"
            assert target.h3_frozen_nvfp4 == (preset["id"] == "lora_nvfp4")
        target.h3_model = "checkpoint.safetensors"
        target.dataset_config = "dataset.toml"
        report = validate_process_config(surface, config)
        assert report["ok"], report["errors"]

    # Switching between the two dense 5090 presets must clear incompatible options cleanly.
    data = ProjectConfig(project_dir=str(tmp_path)).model_dump()
    for preset_id in ("lossless_bf16_5090", "fast_mixed_5090", "lossless_bf16_5090"):
        for section, patch in by_id[preset_id]["patch"].items():
            data[section].update(patch)
        config = ProjectConfig.model_validate(data)
        config.h3_full_finetune.h3_model = "checkpoint.safetensors"
        config.h3_full_finetune.dataset_config = "dataset.toml"
        report = validate_process_config("full_finetune", config)
        assert report["ok"], f"{preset_id}: {report['errors']}"


def test_metadata_endpoints():
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        defaults = client.get("/api/project/defaults")
        metadata = client.get("/api/project/h3-metadata")
        assert defaults.status_code == metadata.status_code == 200
        assert defaults.json()["config"] == ProjectConfig().model_dump(mode="json")
        assert defaults.json()["h3_metadata"] == metadata.json() == get_h3_metadata()


def test_web_only_metadata():
    program = """
import sys
blocked = ('torch','transformers','accelerate','diffusers')
class Guard:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in blocked:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from fastapi import FastAPI
from fastapi.testclient import TestClient
from musubi_tuner.gui_dashboard.routers.projects import router
app=FastAPI()
app.include_router(router)
with TestClient(app) as client:
    assert client.get('/api/project/defaults').json()['h3_metadata']['flags']
    assert client.get('/api/project/h3-metadata').json()['presets']
assert not set(blocked).intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", program], check=True, timeout=30)
