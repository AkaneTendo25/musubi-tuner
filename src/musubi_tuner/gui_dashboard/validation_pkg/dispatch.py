from __future__ import annotations

from typing import Any

from musubi_tuner.gui_dashboard.project_schema import ProjectConfig

from .common import _build_report, _make_issue, _validate_extra_args
from .h3_training import _validate_h3_training
from .inference_and_cache import (
    validate_cache_latents_config,
    validate_cache_preview_config,
    validate_cache_text_config,
    validate_inference_config,
)
from .ltx2_full_finetune import (
    validate_full_finetune_config,
    validate_remote_stage_launcher_config,
    validate_remote_stage_server_config,
)
from .ltx2_training import _validate_ltx2_training
from .rl_and_slider import validate_rl_config, validate_slider_config


def validate_process_config(proc_type: str, config: ProjectConfig) -> dict[str, Any]:
    if proc_type == "training":
        return validate_training_config(config)
    if proc_type == "full_finetune":
        return validate_full_finetune_config(config)
    if proc_type == "remote_stage_server":
        return validate_remote_stage_server_config(config)
    if proc_type == "remote_stage_launcher":
        return validate_remote_stage_launcher_config(config)
    if proc_type == "cache_latents":
        return validate_cache_latents_config(config)
    if proc_type == "cache_text":
        return validate_cache_text_config(config)
    if proc_type == "cache_preview":
        return validate_cache_preview_config(config)
    if proc_type == "inference":
        return validate_inference_config(config)
    if proc_type == "slider_training":
        return validate_slider_config(config)
    if proc_type in ("rl", "rl_cache_rollouts", "rl_train"):
        phase = {"rl_cache_rollouts": "cache_rollouts", "rl_train": "train_rl"}.get(proc_type)
        return validate_rl_config(config, phase=phase)
    return _build_report([], [])


def validate_training_config(config: ProjectConfig) -> dict[str, Any]:
    """Validate GUI training config before launch."""
    t = config.training
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    if t.model_type != "minimax_h3":
        _validate_extra_args(t.extra_args, "training.extra_args", errors)
    if t.max_data_loader_n_workers is not None and t.max_data_loader_n_workers < 0:
        errors.append(
            _make_issue(
                "error",
                "training.max_data_loader_n_workers",
                "DataLoader worker count cannot be negative.",
                label="DataLoader Workers",
                page="training",
            )
        )
    if t.dataloader_prefetch_factor is not None and t.dataloader_prefetch_factor < 1:
        errors.append(
            _make_issue(
                "error",
                "training.dataloader_prefetch_factor",
                "DataLoader prefetch factor must be at least 1.",
                label="DataLoader Prefetch Factor",
                page="training",
            )
        )
    if t.max_data_loader_n_workers == 0:
        if t.dataloader_prefetch_factor is not None:
            warnings.append(
                _make_issue(
                    "warning",
                    "training.dataloader_prefetch_factor",
                    "DataLoader prefetch factor is ignored when the worker count is 0.",
                    label="DataLoader Prefetch Factor",
                    page="training",
                )
            )
        if t.persistent_data_loader_workers:
            warnings.append(
                _make_issue(
                    "warning",
                    "training.persistent_data_loader_workers",
                    "Persistent DataLoader workers are ignored when the worker count is 0.",
                    label="Persistent DataLoader Workers",
                    page="training",
                )
            )
    if str(t.optimizer_type or "").lower() in {"automagic3", "automagicv3"}:
        # The adapted rate lives in optimizer state, so the trainer hands out a
        # dummy scheduler and every external schedule is silently inert.
        if (t.lr_scheduler or "constant") != "constant" or t.lr_warmup_steps or t.lr_decay_steps:
            warnings.append(
                _make_issue(
                    "warning",
                    "training.lr_scheduler",
                    "Automagic3 adapts the learning rate itself; the scheduler, warmup and decay steps have no effect.",
                    label="LR Scheduler",
                    page="training",
                )
            )
    if t.model_type == "minimax_h3":
        return _validate_h3_training(config, errors, warnings)
    return _validate_ltx2_training(config, errors, warnings)
