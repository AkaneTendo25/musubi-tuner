from __future__ import annotations

import copy
import hashlib
import shlex
import sys
import tempfile
from pathlib import Path

from musubi_tuner.gui_dashboard.cli_defaults import get_ltx2_training_network_module_default, get_ltx2_training_output_dir_default
from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.gui_dashboard.training_dashboard_state import get_latest_local_autoresume_state
from musubi_tuner.model_defaults import DEFAULT_GEMMA_ROOT_NAME, DEFAULT_LTX2_CHECKPOINT_NAME, DEFAULT_MODEL_DIR_NAME


def _conditioning_recipe_for_mode(recipe, mode: str):
    """Return a launch-effective recipe without mutating the stored GUI recipe.

    The GUI keeps hidden modality settings so switching modes is reversible. The launcher must still
    ignore blocks that the current mode cannot apply.
    """
    if recipe is None:
        return None
    effective = copy.deepcopy(recipe)
    if mode == "video":
        effective.audio.is_generated = True
        effective.audio.conditions = []
    elif mode == "audio":
        effective.video.is_generated = True
        effective.video.conditions = []
    return effective


def _find_script(name: str) -> str:
    """Find a script in the musubi_tuner package."""
    import musubi_tuner

    pkg_dir = Path(musubi_tuner.__file__).parent
    script = pkg_dir / name
    if script.exists():
        return str(script)
    raise FileNotFoundError(f"Script not found: {name}")


def _default_model_dir(config: ProjectConfig) -> Path:
    return Path(config.model_dir) if config.model_dir else Path.cwd() / DEFAULT_MODEL_DIR_NAME


def _effective_ltx2_checkpoint(config: ProjectConfig, explicit: str) -> str:
    return explicit or config.default_ltx2_checkpoint or str(_default_model_dir(config) / DEFAULT_LTX2_CHECKPOINT_NAME)


def _effective_gemma_root(config: ProjectConfig, explicit: str, gemma_safetensors: str) -> str:
    if gemma_safetensors:
        return ""
    return explicit or config.default_gemma_root or str(_default_model_dir(config) / DEFAULT_GEMMA_ROOT_NAME)


def _effective_gemma_safetensors(config: ProjectConfig, explicit: str, explicit_gemma_root: str = "") -> str:
    # If the user has explicitly set gemma_root on this section AND it points to
    # a real directory, suppress the default_gemma_safetensors fallback so that
    # gemma_root takes priority.
    if explicit_gemma_root and Path(explicit_gemma_root).is_dir():
        return explicit or ""
    return explicit or config.default_gemma_safetensors or ""


def _append_resume_args(
    cmd: list[str],
    config: ProjectConfig,
    section,
    process_type: str = "training",
    *,
    native_autoresume: bool = False,
) -> None:
    if section.resume:
        cmd += ["--resume", section.resume]
        return
    if section.autoresume:
        if native_autoresume:
            cmd.append("--autoresume")
            return
        state_dir = get_latest_local_autoresume_state(config, process_type)
        if state_dir is not None:
            cmd += ["--resume", str(state_dir)]


def _effective_output_dir(explicit: str) -> str:
    return explicit or get_ltx2_training_output_dir_default()


def _default_dataset_cache_directory(config: ProjectConfig) -> str:
    datasets = list(config.dataset.datasets or []) + list(config.dataset.validation_datasets or [])
    for entry in datasets:
        if getattr(entry, "cache_directory", ""):
            return str(entry.cache_directory)
        if getattr(entry, "directory", ""):
            return str(Path(entry.directory) / "cache")
        if getattr(entry, "jsonl_file", ""):
            return str(Path(entry.jsonl_file).parent / "cache")
    return ""


def _effective_cache_preview_input(config: ProjectConfig) -> str:
    return config.caching.cache_preview_input or _default_dataset_cache_directory(config)


def _effective_cache_preview_output(config: ProjectConfig) -> str:
    if config.caching.cache_preview_output:
        return config.caching.cache_preview_output
    if config.project_dir:
        return str(Path(config.project_dir) / "cache_preview")
    return "cache_preview"


def _effective_network_module(explicit: str) -> str:
    return explicit or get_ltx2_training_network_module_default()


def _append_weight_noise_args(cmd: list[str], config_section) -> None:
    mode = str(getattr(config_section, "weight_noise_mode", "none") or "none").lower()
    if mode == "none":
        return
    cmd += ["--weight_noise_mode", str(mode)]
    cmd += ["--weight_noise_scale", str(getattr(config_section, "weight_noise_scale", 0.01))]


def _append_ltx2_performance_args(cmd: list[str], config_section) -> None:
    flags = (
        "ltx2_fused_norm_rope",
        "ltx2_fused_norm_rope_backward",
        "ltx2_compact_av_cross_adaln",
        "ltx2_fp8_placement_scope",
        "ltx2_attn_auto_dispatch",
        "ltx2_flash_attn_4",
        "ltx2_prompt_kv_checkpoint",
        "ltx2_padded_prompt_trim",
        "ltx2_partial_gradient_checkpointing",
        "ltx2_compile_inner_blocks",
        "ltx2_bounded_activation_offload",
        "ltx2_block_swap_async_backward",
        "ltx2_block_swap_trainable_ring",
        "ltx2_validate_training_tensors",
    )
    for name in flags:
        if getattr(config_section, name, False):
            cmd.append(f"--{name}")

    values = (
        ("ltx2_compact_av_cross_adaln_min_tokens", "ltx2_compact_av_cross_adaln"),
        ("ltx2_prompt_kv_checkpoint_max_mb", "ltx2_prompt_kv_checkpoint"),
        ("ltx2_activation_offload_max_inflight", "ltx2_bounded_activation_offload"),
        ("ltx2_activation_offload_keep_trailing", "ltx2_bounded_activation_offload"),
        ("ltx2_activation_offload_min_mb", "ltx2_bounded_activation_offload"),
    )
    for name, enabled_by in values:
        value = getattr(config_section, name, None)
        if getattr(config_section, enabled_by, False) and value is not None:
            cmd += [f"--{name}", str(value)]

    xm_k = int(getattr(config_section, "ltx2_xm_k", 1) or 1)
    if xm_k > 1:
        cmd += ["--ltx2_xm_k", str(xm_k)]


def _training_requests_lycoris(t, network_module: str) -> bool:
    return (
        "lycoris" in (network_module or "").lower()
        or bool(getattr(t, "lycoris_config", ""))
        or bool(getattr(t, "lycoris_algo", ""))
        or getattr(t, "lycoris_factor", None) is not None
        or getattr(t, "lycoris_conv_dim", None) is not None
        or getattr(t, "lycoris_conv_alpha", None) is not None
        or getattr(t, "lycoris_dropout", None) is not None
        or str(getattr(t, "lora_target_preset", "") or "").lower() == "lycoris"
    )


def _effective_training_network_module(t) -> str:
    network_module = _effective_network_module(t.network_module or "")
    if _training_requests_lycoris(t, network_module):
        return "lycoris.kohya"
    return network_module


def _training_network_args_parts(t) -> list[str]:
    network_args_parts = _split_cli_args(t.network_args)

    _append_network_arg(network_args_parts, "rank_dropout", t.rank_dropout)
    _append_network_arg(network_args_parts, "module_dropout", t.module_dropout)
    _append_network_arg(network_args_parts, "use_dora", t.use_dora)
    _append_network_arg(network_args_parts, "use_dora_oft", t.use_dora_oft)
    _append_network_arg(network_args_parts, "use_oft", getattr(t, "use_oft", False))
    _append_network_arg(network_args_parts, "use_rslora", getattr(t, "use_rslora", False))
    _append_network_arg(network_args_parts, "adaptive_rank", t.adaptive_rank)
    _append_network_arg(network_args_parts, "adaptive_rank_target", t.adaptive_rank_target)
    _append_network_arg(network_args_parts, "adaptive_rank_min_rank", t.adaptive_rank_min_rank)
    _append_network_arg(network_args_parts, "adaptive_rank_init_rank", t.adaptive_rank_init_rank)
    _append_network_arg(network_args_parts, "adaptive_rank_quantile", t.adaptive_rank_quantile)
    _append_network_arg(network_args_parts, "adaptive_rank_weight", t.adaptive_rank_weight)
    _append_network_arg(network_args_parts, "algo", getattr(t, "lycoris_algo", "") or None)
    _append_network_arg(network_args_parts, "factor", getattr(t, "lycoris_factor", None))
    _append_network_arg(network_args_parts, "conv_dim", getattr(t, "lycoris_conv_dim", None))
    _append_network_arg(network_args_parts, "conv_alpha", getattr(t, "lycoris_conv_alpha", None))
    _append_network_arg(network_args_parts, "dropout", getattr(t, "lycoris_dropout", None))

    return network_args_parts


def _generated_sample_prompts_path(config: ProjectConfig) -> Path:
    return Path(config.project_dir) / "sample_prompts.generated.txt"


def _effective_training_sample_prompts(config: ProjectConfig, *, prepare_file: bool = True, output_path: Path | None = None) -> str:
    training = config.training
    if training.sample_prompts:
        return training.sample_prompts
    if training.sample_prompts_text.strip():
        output_path = output_path or _generated_sample_prompts_path(config)
        if prepare_file:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(training.sample_prompts_text, encoding="utf-8")
        return str(output_path)
    return ""


def _effective_full_finetune_sample_prompts(config: ProjectConfig) -> str:
    training = config.training
    full_finetune = getattr(config, "full_finetune", None)
    if full_finetune is None:
        return _effective_training_sample_prompts(config)
    if full_finetune.sample_prompts:
        return full_finetune.sample_prompts
    if full_finetune.sample_prompts_text.strip():
        output_path = _generated_sample_prompts_path(config)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(full_finetune.sample_prompts_text, encoding="utf-8")
        return str(output_path)
    if training.sample_prompts:
        return training.sample_prompts
    if training.sample_prompts_text.strip():
        return _effective_training_sample_prompts(config)
    return ""


def _effective_caching_sample_prompts(config: ProjectConfig) -> str:
    caching = config.caching
    if caching.sample_prompts:
        return caching.sample_prompts
    return _effective_training_sample_prompts(config)


def _split_cli_args(raw: str) -> list[str]:
    if not raw:
        return []
    parts = shlex.split(raw, posix=False)
    normalized: list[str] = []
    for part in parts:
        if len(part) >= 2 and part[0] == part[-1] and part[0] in {"'", '"'}:
            normalized.append(part[1:-1])
        else:
            normalized.append(part)
    # Include unambiguous argparse abbreviations, before parsing or logging.
    if any(part.startswith(("--huggingface_t", "--hf_token", "--wandb_a")) for part in normalized):
        raise ValueError("Use external authentication instead of passing credentials in command arguments.")
    return normalized


def _cli_args_has_key(args: list[str], key: str) -> bool:
    prefix = f"{key}="
    return any(part == key or part.startswith(prefix) for part in args)


def _is_qapollo_optimizer_type(optimizer_type: str | None) -> bool:
    opt = (optimizer_type or "").lower()
    return opt in {
        "qapollo",
        "q_apollo",
        "qapollo_adamw",
        "qapolloadamw",
        "q_apollo_adamw",
        "apollo_torch.qapolloadamw",
        "apollo_torch.q_apollo.adamw",
    } or opt.startswith("apollo_torch.q_apollo.")


def _remote_stage_orchestrator_config_path(config: ProjectConfig) -> Path:
    project_key = config.project_dir or config.name or "default"
    digest = hashlib.sha1(project_key.encode("utf-8")).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / f"ltx2_remote_stage_orchestrator_{digest}.json"


def _write_remote_stage_orchestrator_config(config: ProjectConfig) -> Path:
    path = _remote_stage_orchestrator_config_path(config)
    path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
    return path


def _append_network_arg(args_parts: list[str], key: str, value) -> None:
    prefix = f"{key}="
    if any(part.startswith(prefix) for part in args_parts):
        return
    if isinstance(value, bool):
        if value:
            args_parts.append(f"{key}=true")
        return
    if value is None:
        return
    args_parts.append(f"{key}={value}")


def _append_optional(cmd: list[str], flag: str, value) -> None:
    if value is not None:
        cmd += [flag, str(value)]


def _append_metadata_and_upload(cmd: list[str], t) -> None:
    # Metadata
    if t.metadata_title:
        cmd += ["--metadata_title", t.metadata_title]
    if t.metadata_author:
        cmd += ["--metadata_author", t.metadata_author]
    if t.metadata_description:
        cmd += ["--metadata_description", t.metadata_description]
    if t.metadata_license:
        cmd += ["--metadata_license", t.metadata_license]
    if t.metadata_tags:
        cmd += ["--metadata_tags", t.metadata_tags]
    if t.metadata_reso:
        cmd += ["--metadata_reso", t.metadata_reso]
    if t.metadata_arch:
        cmd += ["--metadata_arch", t.metadata_arch]

    # HuggingFace upload
    if t.huggingface_repo_id:
        cmd += ["--huggingface_repo_id", t.huggingface_repo_id]
    if t.huggingface_repo_type:
        cmd += ["--huggingface_repo_type", t.huggingface_repo_type]
    if t.huggingface_path_in_repo:
        cmd += ["--huggingface_path_in_repo", t.huggingface_path_in_repo]
    if t.huggingface_repo_visibility:
        cmd += ["--huggingface_repo_visibility", t.huggingface_repo_visibility]
    if t.save_state_to_huggingface:
        cmd.append("--save_state_to_huggingface")
    if t.resume_from_huggingface:
        cmd.append("--resume_from_huggingface")
    if t.async_upload:
        cmd.append("--async_upload")


def _accelerate_launch_prefix(mixed_precision: str, extra_args: str) -> list[str]:
    extra = _split_cli_args(extra_args)
    cmd = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        *extra,
        "--mixed_precision",
        mixed_precision,
    ]
    return cmd


def _ltx2_timestep_sampling(value: str) -> str:
    return "shifted_logit_normal" if value in ("", "sigma") else value


def _append_key_value_args(args_parts: list[str], raw: str) -> None:
    args_parts.extend(_split_cli_args(raw))


def _append_audio_metrics_args(cmd: list[str], training) -> None:
    if not training.audio_metrics:
        return
    cmd.append("--audio_metrics")
    args_parts: list[str] = []
    _append_key_value_args(args_parts, training.audio_metrics_args)
    if training.audio_metrics_mel_metrics:
        args_parts.append("mel_metrics=true")
        if training.audio_metrics_mel_compute_every != 100:
            args_parts.append(f"mel_compute_every={training.audio_metrics_mel_compute_every}")
    if training.audio_metrics_clap_similarity:
        args_parts.append("clap_similarity=true")
    if training.audio_metrics_clap_fad:
        args_parts.append("clap_fad=true")
        if training.audio_metrics_clap_fad_min_samples != 513:
            args_parts.append(f"clap_fad_min_samples={training.audio_metrics_clap_fad_min_samples}")
    if training.audio_metrics_av_onset_alignment:
        args_parts.append("av_onset_alignment=true")
    if training.audio_metrics_av_desync:
        args_parts.append("av_desync=true")
        args_parts.append(f"av_desync_checkpoint={training.audio_metrics_av_desync_checkpoint}")
        if training.audio_metrics_av_desync_device != "cpu":
            args_parts.append(f"av_desync_device={training.audio_metrics_av_desync_device}")
        if training.audio_metrics_av_desync_max_length_s != 8.0:
            args_parts.append(f"av_desync_max_length_s={training.audio_metrics_av_desync_max_length_s}")
    if args_parts:
        cmd += ["--audio_metrics_args"] + args_parts


def _compile_dynamic_value(value) -> str | None:
    if value in (None, False, ""):
        return None
    if value is True:
        return "true"
    normalized = str(value).lower()
    if normalized in {"true", "false", "auto"}:
        return normalized
    return None


def _append_compile_args(cmd: list[str], t) -> None:
    if getattr(t, "compile", False):
        cmd.append("--compile")
        if getattr(t, "compile_backend", ""):
            cmd += ["--compile_backend", t.compile_backend]
        if getattr(t, "compile_mode", ""):
            cmd += ["--compile_mode", t.compile_mode]
        inductor_config = getattr(t, "inductor_config", "")
        if inductor_config:
            tokens = [tok for tok in inductor_config.replace(",", " ").split() if tok]
            if tokens:
                cmd += ["--inductor_config", *tokens]
        compile_dynamic = _compile_dynamic_value(getattr(t, "compile_dynamic", None))
        if compile_dynamic:
            cmd += ["--compile_dynamic", compile_dynamic]
        if getattr(t, "compile_fullgraph", False):
            cmd.append("--compile_fullgraph")
        if getattr(t, "compile_cache_size_limit", None) is not None:
            cmd += ["--compile_cache_size_limit", str(t.compile_cache_size_limit)]
        if getattr(t, "compile_auto_cache_size_limit", False):
            cmd.append("--compile_auto_cache_size_limit")
        if getattr(t, "compile_fallback_to_eager", False):
            cmd.append("--compile_fallback_to_eager")
        if getattr(t, "compile_cudagraph_mark_step", False):
            cmd.append("--compile_cudagraph_mark_step")

    if getattr(t, "dynamo_backend", "NO") != "NO":
        cmd += ["--dynamo_backend", t.dynamo_backend]
        if getattr(t, "dynamo_mode", None):
            cmd += ["--dynamo_mode", t.dynamo_mode]
        if getattr(t, "dynamo_fullgraph", False):
            cmd.append("--dynamo_fullgraph")
        if getattr(t, "dynamo_dynamic", False):
            cmd.append("--dynamo_dynamic")
        if getattr(t, "dynamo_use_regional_compilation", False):
            cmd.append("--dynamo_use_regional_compilation")


def _append_dataloader_args(cmd: list[str], t) -> None:
    if getattr(t, "max_data_loader_n_workers", None) is not None:
        cmd += ["--max_data_loader_n_workers", str(t.max_data_loader_n_workers)]
    if getattr(t, "persistent_data_loader_workers", False):
        cmd.append("--persistent_data_loader_workers")
    if getattr(t, "dataloader_pin_memory", False):
        cmd.append("--dataloader_pin_memory")
    if getattr(t, "dataloader_prefetch_factor", None) is not None:
        cmd += ["--dataloader_prefetch_factor", str(t.dataloader_prefetch_factor)]


def _append_cuda_args(cmd: list[str], t) -> None:
    if getattr(t, "cuda_allow_tf32", False):
        cmd.append("--cuda_allow_tf32")
    if getattr(t, "cuda_cudnn_benchmark", False):
        cmd.append("--cuda_cudnn_benchmark")
    if getattr(t, "cuda_memory_fraction", None) is not None:
        cmd += ["--cuda_memory_fraction", str(t.cuda_memory_fraction)]


def _append_h2d_block_swap_args(cmd: list[str], settings) -> None:
    if not getattr(settings, "block_swap_h2d_only", False):
        return
    cmd.append("--block_swap_h2d_only")
    ring_size = int(getattr(settings, "block_swap_ring_size", 2) or 2)
    if ring_size != 2:
        cmd += ["--block_swap_ring_size", str(ring_size)]


def _append_advanced_cli_args(cmd: list[str], settings) -> None:
    """Append persisted advanced flags shared by LoRA and full-FT commands."""
    if getattr(settings, "debug_dataset", False):
        cmd.append("--debug_dataset")
    if getattr(settings, "save_precision", None):
        cmd += ["--save_precision", str(settings.save_precision)]
    if getattr(settings, "log_grad_metrics", False):
        cmd.append("--log_grad_metrics")

    if getattr(settings, "int4_convrot_awq_calibration", False):
        cmd.append("--int4_convrot_awq_calibration")
    if getattr(settings, "int4_convrot_awq_scales", ""):
        cmd += ["--int4_convrot_awq_scales", str(settings.int4_convrot_awq_scales)]
    if float(getattr(settings, "int4_convrot_awq_alpha", 0.25)) != 0.25:
        cmd += ["--int4_convrot_awq_alpha", str(settings.int4_convrot_awq_alpha)]
    if getattr(settings, "int4_convrot_activation_calibration_report", ""):
        cmd += [
            "--int4_convrot_activation_calibration_report",
            str(settings.int4_convrot_activation_calibration_report),
        ]
    if int(getattr(settings, "int4_convrot_activation_calibration_batches", 1)) != 1:
        cmd += [
            "--int4_convrot_activation_calibration_batches",
            str(settings.int4_convrot_activation_calibration_batches),
        ]
    if getattr(settings, "int4_convrot_activation_calibration_regex", ""):
        cmd += [
            "--int4_convrot_activation_calibration_regex",
            str(settings.int4_convrot_activation_calibration_regex),
        ]
    if int(getattr(settings, "int4_convrot_activation_calibration_max_rows", 128)) != 128:
        cmd += [
            "--int4_convrot_activation_calibration_max_rows",
            str(settings.int4_convrot_activation_calibration_max_rows),
        ]
    if int(getattr(settings, "int4_convrot_activation_calibration_max_layers", 0)) != 0:
        cmd += [
            "--int4_convrot_activation_calibration_max_layers",
            str(settings.int4_convrot_activation_calibration_max_layers),
        ]
    if getattr(settings, "int4_convrot_activation_calibration_only", False):
        cmd.append("--int4_convrot_activation_calibration_only")
