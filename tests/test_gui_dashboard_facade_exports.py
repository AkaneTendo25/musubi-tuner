"""Regression boundaries for the legacy dashboard import paths."""

import subprocess
import sys
from pathlib import Path

from musubi_tuner.gui_dashboard import command_builder, validation

ROOT = Path(validation.__file__).parent


def test_backend_module_sizes():
    paths = [ROOT / f"{stem}.py" for stem in ("validation", "command_builder", "h3_flag_registry")]
    for package in ("validation_pkg", "builders"):
        paths.extend((ROOT / package).rglob("*.py"))
    sizes = {str(path.relative_to(ROOT)): len(path.read_text(encoding="utf-8").splitlines()) for path in paths}
    assert not {name: n for name, n in sizes.items() if n > 1800}


def test_facade_exports():
    assert validation._H3_CACHE_ROUTE_OPTION_PREFIXES
    assert validation._H3_CONDITIONER_OPTION_PREFIXES
    assert validation._H3_REFERENCE_TIMING_OPTION_PREFIXES

    for module, names in (
        (
            validation,
            """
            _parse_reward_spec_for_validation _has_text _finite_float32 _reference_modalities _split_cli_args
            _validate_extra_args _normalized_cli_args _H3ConditionerArgsParser _h3_conditioner_extra_args
            _h3_cache_route_extra_args _h3_cache_route_settings _validate_h3_cache_image_sizing
            _validate_h3_cache_route_identity _h3_reference_timing_extra_args _h3_owned_2d_sds_conflict
            _accelerate_num_processes _parse_csv_ints _parse_remote_stage_specs _make_issue _group_by_field
            _build_report _dataset_source_label _validate_dataset_entry _validate_h3_dataset_entry _h3_required_vaes
            _has_training_gemma_source _has_inference_gemma_source _has_cache_text_gemma_source
            _has_training_checkpoint _has_full_finetune_checkpoint _has_inference_checkpoint
            _has_cache_text_checkpoint _effective_gemma_safetensors _validate_gemma_quantization_combo
            _has_inline_training_sample_prompts _has_any_sample_prompts _resolve_project_path
            _default_dataset_cache_directory _effective_cache_preview_input _validate_generated_av_metrics
            validate_training_config _validate_h3_full_finetune_config validate_full_finetune_config
            _has_remote_stage_server_checkpoint validate_remote_stage_server_config
            validate_remote_stage_launcher_config _validate_sample_prompt_path _validate_h3_cache_shards
            validate_cache_latents_config validate_cache_text_config validate_cache_preview_config
            validate_inference_config _reward_routes validate_rl_config validate_slider_config
            validate_process_config
        """,
        ),
        (
            command_builder,
            """
            _conditioning_recipe_for_mode _find_script _default_model_dir _effective_ltx2_checkpoint
            _effective_gemma_root _effective_gemma_safetensors _append_resume_args _effective_output_dir
            _default_dataset_cache_directory _effective_cache_preview_input _effective_cache_preview_output
            _effective_network_module _append_weight_noise_args _append_ltx2_performance_args
            _training_requests_lycoris _effective_training_network_module _training_network_args_parts
            _generated_sample_prompts_path _effective_training_sample_prompts _effective_full_finetune_sample_prompts
            _effective_caching_sample_prompts _split_cli_args _cli_args_has_key _is_qapollo_optimizer_type
            _remote_stage_orchestrator_config_path _write_remote_stage_orchestrator_config _append_network_arg
            _append_optional _h3_cache_identity _h3_cache_common_args _build_h3_cache_latents_cmd
            _build_h3_cache_text_cmd _build_h3_inference_cmd _h3_generated_input_path _h3_training_input_sources
            _append_metadata_and_upload _build_h3_training_cmd _accelerate_launch_prefix _ltx2_timestep_sampling
            _append_key_value_args _append_audio_metrics_args _compile_dynamic_value _append_compile_args
            _append_dataloader_args _append_cuda_args _append_h2d_block_swap_args _append_advanced_cli_args
            build_cache_latents_cmd build_cache_text_cmd build_cache_preview_cmd build_inference_cmd
            _append_ltx2_conditioning build_training_cmd _build_h3_full_finetune_cmd build_full_finetune_cmd
            _remote_stage_server_arglist build_remote_stage_server_cmd build_remote_stage_launcher_cmd
            build_slider_training_cmd _set_cli_value _build_h3_slider_training_cmd _rl_common_model_args
            _rl_sample_dim_args _rl_reward_args build_rl_cache_rollouts_cmd build_rl_train_cmd build_cache_dino_cmd
            export_h3_training_dataset_toml
        """,
        ),
    ):
        for name in names.split():
            assert callable(getattr(module, name)), name


def test_facade_overrides_reach_h3_builder(monkeypatch, tmp_path):
    config = command_builder.ProjectConfig(project_dir=str(tmp_path))
    config.training.h3_model = "checkpoint"
    monkeypatch.setattr(command_builder, "_find_script", lambda name: "mock-script")
    monkeypatch.setattr(command_builder, "export_h3_training_dataset_toml", lambda config, output_path: tmp_path / "mock.toml")
    args = command_builder.build_training_cmd(config)
    assert "mock-script" in args
    assert str(tmp_path / "mock.toml") in args


def test_facades_and_submodules_import_without_ml():
    program = """
import importlib, pkgutil, sys
blocked = ('torch','transformers','accelerate','diffusers')
class Guard:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in blocked:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from musubi_tuner.gui_dashboard import builders, validation_pkg, validation, command_builder
for package in (builders, validation_pkg):
    for module in pkgutil.walk_packages(package.__path__, package.__name__ + '.'):
        importlib.import_module(module.name)
assert not set(blocked).intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", program], check=True, timeout=30)
