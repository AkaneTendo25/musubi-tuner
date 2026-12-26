from __future__ import annotations

import math
import shlex
import struct
from pathlib import Path
from typing import Any

from musubi_tuner.gui_dashboard.project_schema import DatasetEntry, ProjectConfig


def _parse_reward_spec_for_validation(spec: str, reward_plugins: str = "") -> tuple[dict[str, float] | None, str | None]:
    """Parse a reward spec, returning ``(weights, error)``.

    Defers the ``ltx2_rewards`` import (which pulls in the zoo registry) into the function
    so importing this validation module stays lightweight. ``reward_plugins`` (whitespace-
    separated .py paths) is loaded first so plugin-defined reward names resolve, mirroring
    the drivers. ``parse_reward_spec`` raises ``KeyError`` for an unregistered reward name
    and ``ValueError`` for a malformed weight.
    """
    try:
        from musubi_tuner.ltx2_rewards import load_reward_plugins, parse_reward_spec, registered_rewards
    except Exception as exc:  # pragma: no cover - registry import should always succeed
        return None, f"could not import the reward registry: {exc}"
    for plugin in (reward_plugins or "").split():
        try:
            load_reward_plugins([plugin])
        except FileNotFoundError:
            return None, f"reward plugin file not found: {plugin}"
        except ValueError:
            pass  # already registered (validation may run repeatedly in one process)
        except Exception as exc:
            return None, f"reward plugin {plugin} failed to load: {exc}"
    try:
        return parse_reward_spec(spec), None
    except KeyError as exc:
        registered = ", ".join(registered_rewards())
        return None, f"{exc.args[0] if exc.args else exc}. Registered rewards: {registered}"
    except (ValueError, TypeError) as exc:
        return None, f"reward spec is malformed: {exc}"


def _has_text(value: str | None) -> bool:
    return bool(value and value.strip())


def _finite_float32(value: float) -> bool:
    try:
        return math.isfinite(struct.unpack("f", struct.pack("f", value))[0])
    except OverflowError:
        return False


def _reference_modalities(raw: str | None) -> tuple[list[str], str | None]:
    if not _has_text(raw):
        return [], None
    parts = str(raw).replace(",", ";").split(";")
    if any(not part.strip() for part in parts):
        return [], "per-reference roles must not contain empty entries"
    values = [part.strip().lower() for part in parts]
    invalid = sorted({value for value in values if value not in {"av", "video", "audio"}})
    if invalid:
        return [], f"per-reference roles must be av, video, or audio, got {invalid}"
    return values, None


def _split_cli_args(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        return shlex.split(raw, posix=False)
    except ValueError:
        return []


def _validate_extra_args(raw: str, field: str, errors: list[dict[str, Any]]) -> None:
    from musubi_tuner.gui_dashboard.command_builder import _split_cli_args as split_command_args

    try:
        split_command_args(raw)
    except ValueError as exc:
        errors.append(_make_issue("error", field, str(exc), page=field.partition(".")[0]))


def _normalized_cli_args(raw: str | None) -> list[str]:
    """Match the command builder's removal of one shell-quoting layer."""
    return [
        item[1:-1] if len(item) >= 2 and item[0] == item[-1] and item[0] in ('"', "'") else item for item in _split_cli_args(raw)
    ]


def _accelerate_num_processes(raw: str | None) -> int | None:
    args = _split_cli_args(raw)
    for index, arg in enumerate(args):
        if arg == "--num_processes" and index + 1 < len(args):
            try:
                return int(args[index + 1])
            except ValueError:
                return None
        if arg.startswith("--num_processes="):
            try:
                return int(arg.split("=", 1)[1])
            except ValueError:
                return None
    return None


def _parse_csv_ints(raw: str | None) -> list[int] | None:
    if not _has_text(raw):
        return []
    values: list[int] = []
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(int(part))
        except ValueError:
            return None
    return values


def _parse_remote_stage_specs(raw: str | None) -> tuple[list[tuple[str, int, int, int]], str | None]:
    if not _has_text(raw):
        return [], None
    specs: list[tuple[str, int, int, int]] = []
    previous_end: int | None = None
    for index, entry in enumerate(str(raw).split(";")):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.rsplit(":", 3)
        if len(parts) != 4:
            return [], "Remote Stage Specs entries must use host:port:start:end."
        host, port_raw, start_raw, end_raw = (part.strip() for part in parts)
        if not host:
            return [], f"Remote stage #{index + 1} host must not be empty."
        try:
            port = int(port_raw)
            start = int(start_raw)
            end = int(end_raw)
        except ValueError:
            return [], f"Remote stage #{index + 1} port/start/end must be integers."
        if not (0 < port < 65536):
            return [], f"Remote stage #{index + 1} port must be in 1..65535."
        if start < 0:
            return [], f"Remote stage #{index + 1} start block must be >= 0."
        if end <= start:
            return [], f"Remote stage #{index + 1} end block must be greater than start block."
        if previous_end is not None and start != previous_end:
            return [], "Remote Stage Specs must be contiguous."
        previous_end = end
        specs.append((host, port, start, end))
    if not specs:
        return [], "Remote Stage Specs must contain at least one stage."
    return specs, None


def _make_issue(
    severity: str, field: str | None, message: str, *, label: str | None = None, page: str | None = None
) -> dict[str, Any]:
    issue: dict[str, Any] = {
        "severity": severity,
        "message": message,
    }
    if field:
        issue["field"] = field
    if label:
        issue["label"] = label
    if page:
        issue["page"] = page
    return issue


def _group_by_field(issues: list[dict[str, Any]]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for issue in issues:
        field = issue.get("field")
        if not field:
            continue
        grouped.setdefault(field, []).append(issue["message"])
    return grouped


def _build_report(errors: list[dict[str, Any]], warnings: list[dict[str, Any]]) -> dict[str, Any]:
    if errors:
        summary = f"Fix {len(errors)} validation error{'s' if len(errors) != 1 else ''} before launch."
    elif warnings:
        summary = f"Validation passed with {len(warnings)} warning{'s' if len(warnings) != 1 else ''}."
    else:
        summary = "Validation passed."

    return {
        "ok": not errors,
        "summary": summary,
        "errors": errors,
        "warnings": warnings,
        "field_errors": _group_by_field(errors),
        "field_warnings": _group_by_field(warnings),
    }


def _dataset_source_label(index: int) -> str:
    return f"Dataset #{index + 1}"


def _validate_dataset_entry(
    entry: DatasetEntry,
    index: int,
    *,
    errors: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
    collection: str = "datasets",
) -> None:
    field_base = f"dataset.{collection}[{index}]"
    label = ("Validation " if collection == "validation_datasets" else "") + _dataset_source_label(index)
    has_directory = _has_text(entry.directory)
    has_jsonl = _has_text(entry.jsonl_file)

    if not has_directory and not has_jsonl:
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.source",
                f"{label}: fill either the media directory or the JSONL file.",
                label=label,
                page="dataset",
            )
        )

    if has_directory and has_jsonl:
        warnings.append(
            _make_issue(
                "warning",
                f"{field_base}.jsonl_file",
                f"{label}: both directory and JSONL file are set. JSONL will take precedence.",
                label=label,
                page="dataset",
            )
        )

    if entry.type != "audio" and entry.reference_frames is not None and entry.reference_frames < 1:
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.reference_frames",
                f"{label}: reference frames must be at least 1.",
                label=label,
                page="dataset",
            )
        )


def _has_training_gemma_source(config: ProjectConfig) -> bool:
    t = config.training
    return any(
        _has_text(value)
        for value in (
            t.gemma_root,
            t.gemma_safetensors,
            config.default_gemma_root,
            config.default_gemma_safetensors,
        )
    )


def _has_inference_gemma_source(config: ProjectConfig) -> bool:
    i = config.inference
    return any(
        _has_text(value)
        for value in (
            i.gemma_root,
            i.gemma_safetensors,
            config.default_gemma_root,
            config.default_gemma_safetensors,
        )
    )


def _has_cache_text_gemma_source(config: ProjectConfig) -> bool:
    c = config.caching
    return any(
        _has_text(value)
        for value in (
            c.gemma_root,
            c.gemma_safetensors,
            config.default_gemma_root,
            config.default_gemma_safetensors,
        )
    )


def _has_training_checkpoint(config: ProjectConfig) -> bool:
    if config.training.model_type == "minimax_h3":
        return _has_text(config.training.h3_model)
    return _has_text(config.training.ltx2_checkpoint) or _has_text(config.default_ltx2_checkpoint)


def _has_full_finetune_checkpoint(config: ProjectConfig) -> bool:
    return _has_text(config.full_finetune.ltx2_checkpoint) or _has_text(config.default_ltx2_checkpoint)


def _has_inference_checkpoint(config: ProjectConfig) -> bool:
    if config.inference.model_type == "minimax_h3":
        return _has_text(config.inference.h3_model)
    return _has_text(config.inference.ltx2_checkpoint) or _has_text(config.default_ltx2_checkpoint)


def _has_cache_text_checkpoint(config: ProjectConfig) -> bool:
    if config.caching.model_type == "minimax_h3":
        return _has_text(config.caching.h3_text_encoder)
    return _has_text(config.caching.ltx2_checkpoint) or _has_text(config.default_ltx2_checkpoint)


def _effective_gemma_safetensors(raw_path: str | None, default_path: str | None, explicit_gemma_root: str | None = None) -> str:
    if _has_text(raw_path):
        return str(raw_path).strip()
    # If the user explicitly set gemma_root to a valid directory, suppress the
    # default_gemma_safetensors fallback so gemma_root takes priority.
    if _has_text(explicit_gemma_root) and Path(str(explicit_gemma_root).strip()).is_dir():
        return ""
    if _has_text(default_path):
        return str(default_path).strip()
    return ""


def _validate_gemma_quantization_combo(
    *,
    errors: list[dict[str, Any]],
    gemma_load_in_8bit: bool,
    gemma_load_in_4bit: bool,
    gemma_safetensors: str,
    field_prefix: str,
    page: str,
) -> None:
    if gemma_load_in_8bit and gemma_load_in_4bit:
        message = "Gemma 8-bit and Gemma 4-bit cannot be enabled together."
        errors.append(_make_issue("error", f"{field_prefix}.gemma_load_in_8bit", message, label="Gemma 8b", page=page))
        errors.append(_make_issue("error", f"{field_prefix}.gemma_load_in_4bit", message, label="Gemma 4b", page=page))

    if gemma_safetensors and (gemma_load_in_8bit or gemma_load_in_4bit):
        errors.append(
            _make_issue(
                "error",
                f"{field_prefix}.gemma_safetensors",
                "Gemma Safetensors cannot be combined with Gemma 8-bit or 4-bit loading.",
                label="Gemma Safetensors",
                page=page,
            )
        )


def _has_inline_training_sample_prompts(config: ProjectConfig) -> bool:
    return _has_text(config.training.sample_prompts_text)


def _has_any_sample_prompts(config: ProjectConfig) -> bool:
    return any(
        (
            _has_text(config.caching.sample_prompts),
            _has_text(config.training.sample_prompts),
            _has_inline_training_sample_prompts(config),
        )
    )


def _resolve_project_path(config: ProjectConfig, raw_path: str | None) -> Path | None:
    if not _has_text(raw_path):
        return None
    path = Path(str(raw_path).strip())
    if path.is_absolute() or not _has_text(config.project_dir):
        return path
    return Path(config.project_dir) / path


def _default_dataset_cache_directory(config: ProjectConfig) -> str:
    datasets = list(config.dataset.datasets or []) + list(config.dataset.validation_datasets or [])
    for entry in datasets:
        if _has_text(getattr(entry, "cache_directory", "")):
            return str(entry.cache_directory).strip()
        if _has_text(getattr(entry, "directory", "")):
            return str(Path(str(entry.directory).strip()) / "cache")
        if _has_text(getattr(entry, "jsonl_file", "")):
            return str(Path(str(entry.jsonl_file).strip()).parent / "cache")
    return ""


def _effective_cache_preview_input(config: ProjectConfig) -> str:
    return config.caching.cache_preview_input or _default_dataset_cache_directory(config)


def _validate_generated_av_metrics(
    training,
    *,
    page: str,
    errors: list[dict[str, Any]],
) -> None:
    fad_enabled = bool(getattr(training, "audio_metrics_clap_fad", False))
    desync_enabled = bool(getattr(training, "audio_metrics_av_desync", False))
    if not (fad_enabled or desync_enabled):
        return

    if not training.audio_metrics:
        errors.append(
            _make_issue(
                "error",
                f"{page}.audio_metrics",
                "Audio Metrics must be enabled for generated AV validation.",
                label="Audio Metrics",
                page=page,
            )
        )
    has_sample_manifest = _has_text(getattr(training, "sample_prompts", "")) or _has_text(
        getattr(training, "sample_prompts_text", "")
    )
    if not has_sample_manifest:
        errors.append(
            _make_issue(
                "error",
                f"{page}.sample_prompts",
                "A deterministic sample manifest is required for generated AV validation.",
                label="Sample Prompts",
                page=page,
            )
        )
    if fad_enabled and int(getattr(training, "audio_metrics_clap_fad_min_samples", 513)) < 2:
        errors.append(
            _make_issue(
                "error",
                f"{page}.audio_metrics_clap_fad_min_samples",
                "FAD-CLAP minimum samples must be at least 2; the runtime also enforces embedding_dimension + 1.",
                label="FAD-CLAP Minimum Samples",
                page=page,
            )
        )
    if desync_enabled:
        checkpoint = str(getattr(training, "audio_metrics_av_desync_checkpoint", "") or "").strip()
        if not checkpoint or not Path(checkpoint).is_file():
            errors.append(
                _make_issue(
                    "error",
                    f"{page}.audio_metrics_av_desync_checkpoint",
                    "AV DeSync requires a readable Synchformer checkpoint.",
                    label="AV DeSync Checkpoint",
                    page=page,
                )
            )
        if float(getattr(training, "audio_metrics_av_desync_max_length_s", 8.0)) <= 0:
            errors.append(
                _make_issue(
                    "error",
                    f"{page}.audio_metrics_av_desync_max_length_s",
                    "AV DeSync maximum duration must be greater than 0.",
                    label="AV DeSync Maximum Duration",
                    page=page,
                )
            )
