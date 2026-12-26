"""Shared GUI validation rules for process launch."""

from __future__ import annotations

import argparse
import ast
import math
import re
import shlex
import struct
from pathlib import Path
from typing import Any

from musubi_tuner.gui_dashboard.cli_defaults import get_ltx2_training_network_module_default
from musubi_tuner.gui_dashboard.project_schema import DatasetEntry, ProjectConfig
from musubi_tuner.minimax_h3.options import parse_scale_schedule
from musubi_tuner.minimax_h3.one_frame import parse_one_frame_options, validate_target_slot_indices
from musubi_tuner.minimax_h3.options import parse_reamplify_schedule
from musubi_tuner.minimax_h3.options import validate_reference_image_short_edge, validate_reference_image_sizing

try:
    from musubi_tuner.ltx2_av_cross_grad_surgery import parse_av_cross_grad_surgery_args
except ModuleNotFoundError:  # LTX-2 is optional on the minimax-h3 branch.

    def parse_av_cross_grad_surgery_args(*args, **kwargs):
        del args, kwargs
        return None


from musubi_tuner.modules.group_lr_args import parse_group_lr_scheduler_args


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


class _H3ConditionerArgsParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ValueError(message)


_H3_CONDITIONER_OPTION_PREFIXES = {
    "cache": {
        "--text_encoder_quantization": "--text_encoder_q",
        "--h3_text_encoder_blocks_to_stream": "--h3_text_e",
        "--h3_nvfp4_scaled_mm": "--h3_n",
        "--nvfp4_scaled_mm": "--nv",
        "--device": "--de",
    },
    "inference": {
        "--text_encoder_quantization": "--text_encoder_",
        "--h3_text_encoder_blocks_to_stream": "--h3_text_e",
        "--h3_nvfp4_scaled_mm": "--h3_nv",
        "--nvfp4_scaled_mm": "--n",
        "--device": "--de",
    },
}


def _h3_conditioner_extra_args(
    raw: str | None, quantization: str, streams: int, scaled_mm: bool, device: str | None, *, route: str
) -> tuple[str, int, bool, str | None, str | None]:
    """Apply the final conditioner flags using the launcher's tokenization and argparse semantics."""
    parser = _H3ConditionerArgsParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--text_encoder_quantization", choices=("none", "int8", "nf4", "nvfp4", "nvfp4_awq"))
    parser.add_argument("--h3_text_encoder_blocks_to_stream", type=int)
    parser.add_argument("--h3_nvfp4_scaled_mm", "--nvfp4_scaled_mm", action="store_true")
    parser.add_argument("--device")
    defaults = argparse.Namespace(
        text_encoder_quantization=quantization,
        h3_text_encoder_blocks_to_stream=streams,
        h3_nvfp4_scaled_mm=scaled_mm,
        device=device,
    )
    try:
        shlex.split(raw or "", posix=False)
        tokens = _normalized_cli_args(raw)
        for index, token in enumerate(tokens):
            name, separator, value = token.partition("=")
            for full, minimum in _H3_CONDITIONER_OPTION_PREFIXES[route].items():
                if len(name) >= len(minimum) and full.startswith(name):
                    tokens[index] = full + separator + value
                    break
        args, _ = parser.parse_known_args(tokens, namespace=defaults)
    except (ValueError, argparse.ArgumentError) as exc:
        return quantization, streams, scaled_mm, device, str(exc)
    return args.text_encoder_quantization, args.h3_text_encoder_blocks_to_stream, args.h3_nvfp4_scaled_mm, args.device, None


_H3_REFERENCE_TIMING_OPTION_PREFIXES = {
    "training": {
        "--reference_video_fps": "--reference_video_f",
        "--h3_reference_video_stride_rope": "--h3_reference_v",
    },
    "inference": {
        "--reference_video_fps": "--reference_video_f",
        "--h3_reference_video_stride_rope": "--h3_reference_v",
    },
}


# Shortest unambiguous forms in the real entrypoint parsers. Regression tests
# compare every prefix against those parsers, including learned-context training.
_H3_CACHE_ROUTE_OPTION_PREFIXES = {
    "cache": {
        "--task": "--ta",
        "--one_frame": "--o",
        "--h3_image_mode": "--h3_image_m",
        "--h3_keyframe_visuals": "--h3_k",
        "--teacher_conditions": "--tea",
        "--h3_reference_route": "--h3_r",
        "--h3_dop_trigger": "--h3_dop_t",
        "--h3_dop_class_prompt": "--h3_dop_cl",
        "--h3_dop_caption_mode": "--h3_dop_ca",
        "--h3_image_frame_count": "--h3_image_f",
        "--reference_image_short_edge": "--reference_image_sh",
        "--reference_image_size_mode": "--reference_image_si",
        "--reference_image_max_pixels": "--reference_image_m",
    },
    "latent": {
        "--task": "--t",
        "--one_frame": "--o",
        "--h3_image_mode": "--h3_image_m",
        "--h3_image_frame_count": "--h3_image_f",
        "--reference_image_short_edge": "--reference_image_sh",
        "--reference_image_size_mode": "--reference_image_si",
        "--reference_image_max_pixels": "--reference_image_m",
    },
    "training": {
        "--h3_reference_route": "--h3_reference_r",
        "--h3_training_mode": "--h3_traini",
        "--one_frame": "--on",
        "--dataset_config": "--datas",
        "--config_file": "--con",
    },
    "inference": {"--h3_reference_route": "--h3_reference_r", "--frame_count": "--fra"},
}


def _h3_cache_route_extra_args(raw: str | None, defaults: argparse.Namespace, *, route: str):
    """Apply supported trailing overrides without mistaking ambiguous prefixes for flags."""
    parser = _H3ConditionerArgsParser(add_help=False, allow_abbrev=False)
    if route in {"cache", "latent"}:
        parser.add_argument("--task", choices=("t2va", "i2va", "fl2va", "l2va", "ref2va", "ref2va_omni"))
        parser.add_argument("--one_frame", action="store_true")
        parser.add_argument("--h3_image_mode", choices=("none", "first", "first_last"))
        parser.add_argument("--h3_image_frame_count", type=int)
        parser.add_argument("--reference_image_short_edge", type=int)
        parser.add_argument("--reference_image_size_mode", choices=("short_edge", "target_area"))
        parser.add_argument("--reference_image_max_pixels", type=int)
    if route == "cache":
        parser.add_argument("--h3_text_visual_max_pixels", type=int)
        parser.add_argument("--h3_keyframe_visuals")
        parser.add_argument("--teacher_conditions", choices=("first,last", "ref", "subject_ref"))
        parser.add_argument("--h3_dop_trigger")
        parser.add_argument("--h3_dop_class_prompt")
        parser.add_argument("--h3_dop_caption_mode", choices=("class", "bare"))
    if route == "training":
        parser.add_argument("--h3_training_mode", choices=("fl2va", "ref2va", "ref2va_omni"))
        parser.add_argument("--one_frame", action="store_true")
        parser.add_argument("--dataset_config")
        parser.add_argument("--config_file")
    if route == "inference":
        parser.add_argument("--frame_count", type=int)
    if route != "latent":
        parser.add_argument("--h3_reference_route", choices=("dual", "qwen_image_only", "dit_latent_only", "text_only"))
    try:
        shlex.split(raw or "", posix=False)
        tokens = _normalized_cli_args(raw)
        for index, token in enumerate(tokens):
            name, separator, value = token.partition("=")
            for full, minimum in _H3_CACHE_ROUTE_OPTION_PREFIXES[route].items():
                if len(name) >= len(minimum) and full.startswith(name):
                    tokens[index] = full + separator + value
                    break
        parsed, _ = parser.parse_known_args(tokens, namespace=defaults)
    except (ValueError, argparse.ArgumentError) as exc:
        return defaults, str(exc)
    return parsed, None


def _h3_cache_route_settings(c, *, route: str = "cache"):
    defaults = argparse.Namespace(
        task=c.h3_task,
        one_frame=c.h3_one_frame,
        h3_image_mode=c.h3_image_mode,
        h3_image_frame_count=c.h3_image_frame_count,
        reference_image_short_edge=c.h3_reference_image_short_edge,
        reference_image_size_mode=c.h3_reference_image_size_mode,
        reference_image_max_pixels=c.h3_reference_image_max_pixels,
    )
    if route == "cache":
        defaults.h3_keyframe_visuals = c.h3_keyframe_visuals
        defaults.teacher_conditions = c.h3_teacher_conditions or None
        defaults.h3_reference_route = c.h3_reference_route
        bare = bool(c.h3_dop_trigger and c.h3_dop_caption_mode == "bare")
        class_pair = bool(c.h3_dop_trigger and c.h3_dop_caption_mode == "class" and c.h3_dop_class_prompt)
        defaults.h3_dop_trigger = c.h3_dop_trigger if bare or class_pair else ""
        defaults.h3_dop_class_prompt = c.h3_dop_class_prompt if class_pair else ""
        defaults.h3_dop_caption_mode = "bare" if bare else "class"
    raw = c.cache_text_extra_args if route == "cache" else c.cache_latents_extra_args
    return _h3_cache_route_extra_args(raw, defaults, route=route)


def _validate_h3_cache_image_sizing(settings: argparse.Namespace, errors: list[dict[str, Any]]) -> None:
    try:
        validate_reference_image_short_edge(settings.reference_image_short_edge)
    except ValueError as exc:
        errors.append(_make_issue("error", "caching.h3_reference_image_short_edge", str(exc), page="caching"))
    try:
        validate_reference_image_sizing(settings.reference_image_size_mode, settings.reference_image_max_pixels)
    except ValueError as exc:
        errors.append(_make_issue("error", "caching.h3_reference_image_max_pixels", str(exc), page="caching"))


def _validate_h3_cache_route_identity(
    config: ProjectConfig, errors: list[dict[str, Any]], warnings: list[dict[str, Any]], *, consumer: str
) -> None:
    cache, cache_error = _h3_cache_route_settings(config.caching)
    if cache_error:
        return  # The text-cache validation reports malformed cache flags.
    section = getattr(config, consumer)
    if consumer == "training":
        if section.dataset_manifest or not config.dataset.datasets:
            return  # The GUI cannot establish which cache an external dataset uses.
        defaults = argparse.Namespace(
            h3_reference_route=section.h3_reference_route or "dual",
            h3_training_mode=section.h3_training_mode,
            one_frame=section.h3_one_frame,
            dataset_config=section.dataset_config or None,
            config_file=section.config_file or None,
        )
    else:
        if not section.lora_weight:
            return  # Inference without a selected LoRA has no connection to this cache.
        defaults = argparse.Namespace(
            h3_reference_route=section.h3_reference_route or "dual",
            frame_count=1 if section.h3_one_frame else section.h3_frame_count,
        )
    selected, error = _h3_cache_route_extra_args(section.extra_args, defaults, route=consumer)
    if error:
        errors.append(_make_issue("error", f"{consumer}.extra_args", f"Invalid reference-route arguments: {error}", page=consumer))
    elif consumer == "training" and (selected.dataset_config or selected.config_file):
        return  # A trailing override can select an external dataset/config as well.
    elif selected.h3_reference_route != cache.h3_reference_route:
        # A training job using the GUI dataset reads these caches. An inference
        # LoRA may instead come from another project, so that comparison is advisory.
        severity = "error" if consumer == "training" else "warning"
        (errors if consumer == "training" else warnings).append(
            _make_issue(
                severity,
                f"{consumer}.extra_args",
                f"The {consumer} reference route {selected.h3_reference_route!r} differs from the configured text-cache route "
                f"{cache.h3_reference_route!r}. Use the route of the cache/LoRA used for this run.",
                page=consumer,
            )
        )


def _h3_reference_timing_extra_args(raw: str | None, fps: float, stride: bool, *, route: str) -> tuple[float, bool, str | None]:
    """Apply trailing timing options using the launcher's tokenization and argparse semantics."""
    parser = _H3ConditionerArgsParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--reference_video_fps", type=float)
    parser.add_argument("--h3_reference_video_stride_rope", action="store_true")
    defaults = argparse.Namespace(reference_video_fps=fps, h3_reference_video_stride_rope=stride)
    try:
        shlex.split(raw or "", posix=False)
        tokens = _normalized_cli_args(raw)
        for index, token in enumerate(tokens):
            name, separator, value = token.partition("=")
            for full, minimum in _H3_REFERENCE_TIMING_OPTION_PREFIXES[route].items():
                if len(name) >= len(minimum) and full.startswith(name):
                    tokens[index] = full + separator + value
                    break
        args, _ = parser.parse_known_args(tokens, namespace=defaults)
    except (ValueError, argparse.ArgumentError) as exc:
        return fps, stride, str(exc)
    return args.reference_video_fps, args.h3_reference_video_stride_rope, None


def _h3_owned_2d_sds_conflict(raw: str | None, extra: str | None) -> bool:
    # Mirror argparse's last-occurrence-wins behavior for the trainer's nargs="*" option.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    # These are the trainer's unambiguous prefixes; --network_a also matches --network_alpha.
    parser.add_argument("--network_args", "--network_arg", "--network_ar", nargs="*")
    argv = ["--network_args", *_normalized_cli_args(raw), "--_h3_network_args_end", *_normalized_cli_args(extra)]
    try:
        parsed, _ = parser.parse_known_args(argv)
    except (argparse.ArgumentError, SystemExit):
        return False
    for item in reversed(parsed.network_args or []):
        if item.startswith("sds="):
            return item[4:].lower() in ("true", "1")
    return False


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


def _validate_h3_dataset_entry(
    entry: DatasetEntry,
    index: int,
    *,
    errors: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
    collection: str = "datasets",
    one_frame: bool = False,
) -> None:
    _validate_dataset_entry(
        entry,
        index,
        errors=errors,
        warnings=warnings,
        collection=collection,
    )
    field_base = f"dataset.{collection}[{index}]"
    label = ("Validation " if collection == "validation_datasets" else "") + _dataset_source_label(index)
    if (
        entry.control_directory
        or entry.extra_control_directories
        or entry.reference_audio_directory
        or entry.extra_reference_audio_directories
    ):
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.source",
                f"{label}: H3 sources must use the explicit source image, video, and audio directory fields.",
                label=label,
                page="dataset",
            )
        )
    modalities = [part.strip() for part in entry.control_modalities.replace(",", ";").split(";") if part.strip()]
    if entry.control_modality or modalities:
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.control_modalities",
                f"{label}: migrate legacy control roles to the explicit source reference role fields.",
                label=label,
                page="dataset",
            )
        )
    source_modalities = {modality for modality in ("image", "video", "audio") if getattr(entry, f"source_{modality}_directory", "")}
    fixed_role = entry.source_reference_modality or ""
    ordered_roles, ordered_roles_error = _reference_modalities(entry.source_reference_modalities)
    video_mode = entry.source_video_audio_mode or ""
    if fixed_role and fixed_role not in {"av", "video", "audio"}:
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.source_reference_modality",
                f"{label}: fixed source-reference role must be av, video, or audio.",
                label=label,
                page="dataset",
            )
        )
    if video_mode and video_mode not in {"video", "av", "audio"}:
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.source_video_audio_mode",
                f"{label}: video contribution mode must be video, av, or audio.",
                label=label,
                page="dataset",
            )
        )
    if ordered_roles_error:
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.source_reference_modalities",
                f"{label}: {ordered_roles_error}.",
                label=label,
                page="dataset",
            )
        )
    if fixed_role and ordered_roles:
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.source_reference_modalities",
                f"{label}: choose either one fixed source-reference role or an ordered role list.",
                label=label,
                page="dataset",
            )
        )
    if (fixed_role or ordered_roles) and not source_modalities and not _has_text(entry.jsonl_file):
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.source_reference_modality",
                f"{label}: source-reference roles require explicit source directories or JSONL references.",
                label=label,
                page="dataset",
            )
        )
    if video_mode and (fixed_role or ordered_roles):
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.source_video_audio_mode",
                f"{label}: video contribution mode cannot be combined with fixed/per-reference roles.",
                label=label,
                page="dataset",
            )
        )
    if video_mode and (entry.source_video_audio_embedded or entry.source_video_audio_paired):
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.source_video_audio_mode",
                f"{label}: video contribution mode cannot be combined with embedded or paired source AV.",
                label=label,
                page="dataset",
            )
        )
    if video_mode and "video" not in source_modalities:
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.source_video_audio_mode",
                f"{label}: video contribution mode requires a source video directory.",
                label=label,
                page="dataset",
            )
        )
    if video_mode in {"av", "audio"} and "audio" in source_modalities:
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.source_video_audio_mode",
                f"{label}: {video_mode} video contribution cannot use a separate source audio directory.",
                label=label,
                page="dataset",
            )
        )
    fixed_role_incompatible = (
        (
            fixed_role == "av"
            and ("image" in source_modalities or ("audio" in source_modalities and not entry.source_video_audio_paired))
        )
        or (fixed_role == "video" and "audio" in source_modalities and not entry.source_video_audio_paired)
        or (fixed_role == "audio" and "image" in source_modalities)
    )
    if fixed_role_incompatible:
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.source_reference_modality",
                f"{label}: fixed {fixed_role} role is incompatible with the configured source directory types.",
                label=label,
                page="dataset",
            )
        )
    probabilities = (
        entry.control_modality_probability_av,
        entry.control_modality_probability_video,
        entry.control_modality_probability_audio,
    )
    numeric_probabilities = None
    aligned_guide_values = [part.strip() for part in entry.aligned_guide_indices.replace(";", ",").split(",") if part.strip()]
    aligned_guide_indices = None
    if aligned_guide_values:
        try:
            aligned_guide_indices = tuple(int(value) for value in aligned_guide_values)
        except ValueError:
            errors.append(
                _make_issue(
                    "error",
                    f"{field_base}.aligned_guide_indices",
                    f"{label}: aligned guide indices must be comma-separated integers.",
                    label=label,
                    page="dataset",
                )
            )
        else:
            if any(value < 0 for value in aligned_guide_indices) or len(set(aligned_guide_indices)) != len(aligned_guide_indices):
                errors.append(
                    _make_issue(
                        "error",
                        f"{field_base}.aligned_guide_indices",
                        f"{label}: aligned guide indices must be unique and non-negative.",
                        label=label,
                        page="dataset",
                    )
                )
            if "video" not in source_modalities and not _has_text(entry.jsonl_file):
                errors.append(
                    _make_issue(
                        "error",
                        f"{field_base}.aligned_guide_indices",
                        f"{label}: aligned guides require a source video directory or JSONL video reference.",
                        label=label,
                        page="dataset",
                    )
                )
            if fixed_role == "audio" or video_mode == "audio":
                errors.append(
                    _make_issue(
                        "error",
                        f"{field_base}.aligned_guide_indices",
                        f"{label}: aligned guides must resolve to video, not an audio-only role.",
                        label=label,
                        page="dataset",
                    )
                )
            if ordered_roles:
                missing_roles = [value for value in aligned_guide_indices if value >= len(ordered_roles)]
                audio_roles = [
                    value for value in aligned_guide_indices if value < len(ordered_roles) and ordered_roles[value] == "audio"
                ]
                if missing_roles:
                    errors.append(
                        _make_issue(
                            "error",
                            f"{field_base}.aligned_guide_indices",
                            f"{label}: aligned guide indices have no matching ordered source roles: {missing_roles}.",
                            label=label,
                            page="dataset",
                        )
                    )
                if audio_roles:
                    errors.append(
                        _make_issue(
                            "error",
                            f"{field_base}.aligned_guide_indices",
                            f"{label}: aligned guide indices select audio-only roles: {audio_roles}.",
                            label=label,
                            page="dataset",
                        )
                    )
    if any(value is not None for value in probabilities):
        if fixed_role or ordered_roles:
            errors.append(
                _make_issue(
                    "error",
                    f"{field_base}.control_modality_probability_av",
                    f"{label}: stochastic source probabilities cannot be combined with fixed/per-reference roles.",
                    label=label,
                    page="dataset",
                )
            )
        if any(value is None for value in probabilities):
            errors.append(
                _make_issue(
                    "error",
                    f"{field_base}.control_modality_probability_av",
                    f"{label}: AV, video, and audio source probabilities must all be set.",
                    label=label,
                    page="dataset",
                )
            )
        else:
            numeric = tuple(float(value) for value in probabilities)
            numeric_probabilities = numeric
            if any(not math.isfinite(value) or value < 0 for value in numeric) or not math.isclose(
                sum(numeric), 1.0, rel_tol=0.0, abs_tol=1e-6
            ):
                errors.append(
                    _make_issue(
                        "error",
                        f"{field_base}.control_modality_probability_av",
                        f"{label}: H3 source probabilities must be non-negative and sum to 1.",
                        label=label,
                        page="dataset",
                    )
                )
        if not source_modalities:
            errors.append(
                _make_issue(
                    "error",
                    f"{field_base}.control_modality_probability_av",
                    f"{label}: source probabilities require at least one explicit source directory.",
                    label=label,
                    page="dataset",
                )
            )
    if numeric_probabilities is not None and aligned_guide_indices:
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.aligned_guide_indices",
                f"{label}: aligned guides cannot be combined with stochastic source-modality probabilities.",
                label=label,
                page="dataset",
            )
        )
    if numeric_probabilities is not None and source_modalities:
        effective_sources = set(source_modalities)
        if video_mode == "audio":
            effective_sources.discard("video")
            effective_sources.add("audio")
        elif video_mode == "av":
            effective_sources.add("audio")
        has_visual_source = bool(effective_sources.intersection({"image", "video"}))
        has_audio_source = bool(effective_sources.intersection({"image", "audio"})) or entry.source_video_audio_embedded
        if numeric_probabilities[1] > 0 and not has_visual_source:
            errors.append(
                _make_issue(
                    "error",
                    f"{field_base}.control_modality_probability_video",
                    f"{label}: a non-zero video-source probability requires an image or video source.",
                    label=label,
                    page="dataset",
                )
            )
        if numeric_probabilities[2] > 0 and not has_audio_source:
            errors.append(
                _make_issue(
                    "error",
                    f"{field_base}.control_modality_probability_audio",
                    f"{label}: a non-zero audio-source probability requires an image or declared audio-bearing source.",
                    label=label,
                    page="dataset",
                )
            )
    if entry.source_video_audio_paired and not {"video", "audio"}.issubset(source_modalities):
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.source_video_audio_paired",
                f"{label}: paired source AV requires both source video and source audio directories.",
                label=label,
                page="dataset",
            )
        )
    if entry.source_video_audio_embedded and (
        "video" not in source_modalities or "audio" in source_modalities or entry.source_video_audio_paired
    ):
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.source_video_audio_embedded",
                f"{label}: embedded source audio requires only a source video directory and cannot be combined with paired AV.",
                label=label,
                page="dataset",
            )
        )
    if entry.h3_image_frame_count is not None and (entry.h3_image_frame_count < 5 or (entry.h3_image_frame_count - 5) % 17 != 0):
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.h3_image_frame_count",
                f"{label}: H3 conditioned-image frame count must satisfy frame_count % 17 == 5.",
                label=label,
                page="dataset",
            )
        )
    if entry.fp_1f_clean_indices is not None:
        if entry.type != "image":
            errors.append(
                _make_issue(
                    "error",
                    f"{field_base}.fp_1f_clean_indices",
                    f"{label}: one-frame control indices are valid only for image datasets.",
                    label=label,
                    page="dataset",
                )
            )
        if not entry.fp_1f_clean_indices or (
            entry.fp_1f_target_indices is None and any(value < 0 for value in entry.fp_1f_clean_indices)
        ):
            errors.append(
                _make_issue(
                    "error",
                    f"{field_base}.fp_1f_clean_indices",
                    f"{label}: one-frame control indices must be non-empty; negative positions require a target-indices list.",
                    label=label,
                    page="dataset",
                )
            )
        if entry.fp_1f_target_index is None and entry.fp_1f_target_indices is None:
            errors.append(
                _make_issue(
                    "error",
                    f"{field_base}.fp_1f_target_index",
                    f"{label}: timed one-frame controls require an explicit target index.",
                    label=label,
                    page="dataset",
                )
            )
    if entry.fp_1f_target_index is not None and entry.fp_1f_target_index < 0:
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.fp_1f_target_index",
                f"{label}: one-frame target index must be non-negative.",
                label=label,
                page="dataset",
            )
        )
    if entry.fp_1f_target_indices is not None:
        field = f"{field_base}.fp_1f_target_indices"
        message = None
        if not entry.fp_1f_target_indices:
            message = "target indices must be a non-empty integer array"
        elif entry.fp_1f_target_index is not None:
            message = "choose target index or target indices, not both"
        elif one_frame and entry.type == "image":
            try:
                validate_target_slot_indices(entry.fp_1f_target_indices, entry.fp_1f_clean_indices or ())
                if (len(entry.fp_1f_target_indices) > 1) != entry.multiple_target:
                    raise ValueError("multiple target slots require Ordered Image Targets; a single slot must disable it")
            except ValueError as exc:
                message = str(exc)
        if message:
            errors.append(_make_issue("error", field, f"{label}: {message}.", label=label, page="dataset"))
    if entry.type in {"video", "audio"} and (entry.target_frames < 5 or (entry.target_frames - 5) % 17 != 0):
        errors.append(
            _make_issue(
                "error",
                f"{field_base}.target_frames",
                f"{label}: H3 video/audio target frames must satisfy frame_count % 17 == 5 (for example 124).",
                label=label,
                page="dataset",
            )
        )
    if getattr(entry, "conditioning_mask_directory", ""):
        if entry.type == "audio" or entry.h3_target_modalities == "audio":
            errors.append(
                _make_issue(
                    "error",
                    f"{field_base}.conditioning_mask_directory",
                    f"{label}: conditioning masks are video-only and cannot be declared on an audio target.",
                    label=label,
                    page="dataset",
                )
            )
        if entry.batch_size > 1:
            # Observed rows are shared by the whole batch, so one authored region
            # per step is all the packer can pin.
            errors.append(
                _make_issue(
                    "error",
                    f"{field_base}.batch_size",
                    f"{label}: dataset conditioning masks pin one region per step; use batch size 1.",
                    label=label,
                    page="dataset",
                )
            )


def _h3_required_vaes(config: ProjectConfig) -> tuple[bool, bool]:
    requires_video = False
    requires_audio = bool(config.caching.h3_one_frame)
    rows = list(config.dataset.datasets or []) + list(config.dataset.validation_datasets or [])
    for entry in rows:
        target_mode = "video" if entry.type == "image" else "audio" if entry.type == "audio" else entry.h3_target_modalities
        requires_video |= target_mode != "audio"
        requires_audio |= entry.type in {"video", "audio"} and target_mode != "video"

        ordered_roles, _ = _reference_modalities(entry.source_reference_modalities)
        fixed_role = entry.source_reference_modality or ""
        if ordered_roles:
            aligned_indices: set[int] = set()
            aligned_values = [part.strip() for part in entry.aligned_guide_indices.replace(";", ",").split(",") if part.strip()]
            if aligned_values:
                try:
                    parsed_indices = tuple(int(value) for value in aligned_values)
                except ValueError:
                    pass
                else:
                    if all(value >= 0 for value in parsed_indices) and len(set(parsed_indices)) == len(parsed_indices):
                        aligned_indices = set(parsed_indices)
            requires_video |= any(role in {"av", "video"} for role in ordered_roles)
            requires_audio |= any(
                role == "audio" or (role == "av" and index not in aligned_indices) for index, role in enumerate(ordered_roles)
            )
        elif fixed_role:
            requires_video |= fixed_role in {"av", "video"}
            requires_audio |= fixed_role in {"av", "audio"}
        else:
            if entry.source_image_directory:
                requires_video = True
            if entry.source_video_directory:
                requires_video |= entry.source_video_audio_mode != "audio"
                requires_audio |= entry.source_video_audio_mode in {"av", "audio"}
            if entry.source_audio_directory or entry.source_video_audio_embedded:
                requires_audio = True
    return requires_video, requires_audio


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
        from musubi_tuner.gui_dashboard.h3_training_validation import validate_h3_training_options

        validate_h3_training_options(config, errors, warnings)
        training_defaults = argparse.Namespace(
            h3_reference_route=t.h3_reference_route or "dual",
            h3_training_mode=t.h3_training_mode,
            one_frame=t.h3_one_frame,
            dataset_config=t.dataset_config or None,
            config_file=t.config_file or None,
        )
        effective_training, training_args_error = _h3_cache_route_extra_args(t.extra_args, training_defaults, route="training")
        effective_cache, _ = _h3_cache_route_settings(config.caching)
        gui_dataset_active = not (effective_training.dataset_config or effective_training.config_file or t.dataset_manifest)
        if training_args_error:
            errors.append(
                _make_issue("error", "training.extra_args", f"Invalid H3 arguments: {training_args_error}", page="training")
            )
        _validate_h3_cache_route_identity(config, errors, warnings, consumer="training")
        reference_fps, reference_stride, timing_error = _h3_reference_timing_extra_args(
            t.extra_args, t.reference_video_fps, t.h3_reference_video_stride_rope, route="training"
        )
        if timing_error:
            errors.append(
                _make_issue("error", "training.extra_args", f"Invalid reference timing arguments: {timing_error}", page="training")
            )
        if not math.isfinite(reference_fps) or reference_fps < 0 or (reference_stride and reference_fps == 0):
            errors.append(
                _make_issue(
                    "error",
                    "training.reference_video_fps",
                    "Reference FPS must be finite and non-negative, and positive with source-time RoPE.",
                    label="Reference Video FPS",
                    page="training",
                )
            )
        if (
            gui_dataset_active
            and any(
                entry.fp_1f_clean_indices is not None for entry in (*config.dataset.datasets, *config.dataset.validation_datasets)
            )
            and not effective_training.one_frame
        ):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_one_frame",
                    "Datasets with fp_1f_clean_indices require H3 one-frame training.",
                    label="H3 One Frame",
                    page="training",
                )
            )
        allowed_h3_timestep_sampling = {"uniform", "sigmoid", "shift", "logsnr", "sigma"}
        if t.h3_timestep_sampling not in allowed_h3_timestep_sampling:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_timestep_sampling",
                    "H3 timestep sampling must use an unshifted base distribution: uniform, sigmoid, shift, logsnr, or sigma.",
                    label="H3 Timestep Sampling",
                    page="training",
                )
            )
        if t.num_timestep_buckets is not None and t.h3_timestep_sampling == "sigma":
            errors.append(
                _make_issue(
                    "error",
                    "training.num_timestep_buckets",
                    "H3 sigma sampling does not consume timestep buckets; use uniform or disable bucketing.",
                    label="Timestep Buckets",
                    page="training",
                )
            )
        cache_task = effective_cache.task
        compatible_tasks = (
            {"t2va", "i2va", "fl2va", "l2va"}
            if effective_training.h3_training_mode == "fl2va"
            else {effective_training.h3_training_mode}
        )
        if gui_dataset_active and cache_task not in compatible_tasks:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_task",
                    f"H3 {effective_training.h3_training_mode.upper()} training is incompatible with {cache_task.upper()} text caches.",
                    label="H3 Conditioning Task",
                    page="caching",
                )
            )
        if not _has_text(t.h3_model):
            errors.append(
                _make_issue(
                    "error", "training.h3_model", "MiniMax H3 DiT checkpoint is required.", label="H3 Model", page="training"
                )
            )

        def h3_error(field: str, message: str) -> None:
            errors.append(_make_issue("error", f"training.{field}", message, page="training"))

        network_args = tuple(_normalized_cli_args(t.network_args))

        if t.h3_lora_owned_2d:
            if t.h3_training_type == "learned_context":
                h3_error("h3_lora_owned_2d", "Owned 2-D LoRA requires LoRA or slider training.")
            elif _h3_owned_2d_sds_conflict(t.network_args, t.extra_args):
                h3_error("h3_lora_owned_2d", "Owned 2-D LoRA does not support SDS-LoRA.")

        new_float_controls = (
            "h3_field_preservation_weight",
            "h3_projection_scale",
            "h3_repair_reference_weight",
            "h3_repair_null_anchor_weight",
            "h3_repair_preservation_probability",
            "h3_repair_caption_probability",
            "h3_reamplify_probability",
            "h3_rollout_inactive_weight",
            "h3_rollout_inactive_probability",
            "h3_teacher_ema_decay",
            "h3_rollout_teacher_match_sigma_max",
            "h3_rollout_teacher_match_dc_weight",
            "h3_rollout_teacher_match_mag_weight",
            "h3_rollout_teacher_match_preservation_weight",
            "h3_sparse_teacher_loss_weight",
        )
        for field in new_float_controls:
            value = getattr(t, field)
            if value is not None and not math.isfinite(value):
                h3_error(field, "This H3 control must be finite.")

        repair_options = (
            t.h3_repair_scale is not None
            or t.h3_repair_reference_weight != 0
            or t.h3_repair_null_anchor_weight != 0
            or t.h3_repair_preservation_probability != 0
            or t.h3_repair_caption_anchors != 4
            or t.h3_repair_caption_probability != 1
            or t.h3_repair_sigma_weight is not None
            or t.h3_repair_target_multiplier is not None
        )
        if repair_options and t.h3_repair_reference is None:
            h3_error("h3_repair_reference", "Repair options require an empty or caption repair reference.")
        if t.h3_repair_reference is not None and t.h3_repair_scale is None:
            h3_error("h3_repair_scale", "Repair requires a reconstruction scale.")
        if t.h3_repair_scale is not None:
            try:
                repair_schedule = parse_scale_schedule(t.h3_repair_scale)
                for field, lengths in (("h3_repair_sigma_weight", (2, 3)), ("h3_repair_target_multiplier", (3,))):
                    raw_values = getattr(t, field)
                    if raw_values is None:
                        continue
                    values = tuple(float(item.strip()) for item in raw_values.split(","))
                    if len(values) not in lengths or any(not math.isfinite(value) or value <= 0 for value in values):
                        raise ValueError(f"{field} requires {lengths} finite positive values")
                if t.h3_repair_target_multiplier:
                    for sigma, multiplier in zip((0.40, 0.80, 0.95), values):
                        scale = max(1.0, repair_schedule[0] + repair_schedule[1] * sigma)
                        if multiplier * (1 - 1 / scale) > 1 + 1e-7:
                            raise ValueError("h3_repair_target_multiplier extrapolates past the reference branch")
            except (TypeError, ValueError) as error:
                h3_error("h3_repair_scale", str(error))
        repair_conflicts = (
            t.h3_guidance_distillation_scale is not None
            or bool(t.h3_guidance_scale_range)
            or bool(getattr(t, "h3_teacher_matching", False))
            or t.h3_rollout_supervision
            or t.h3_two_teacher_loss_weight > 0
            or t.h3_two_teacher_snapshot_step > 0
            or t.h3_base_preservation_loss_weight > 0
            or t.h3_guidance_null_anchor_weight > 0
            or t.h3_dop_loss_weight > 0
            or t.h3_frame_sigma_jitter > 0
            or t.h3_qwen_control_dropout_rate > 0
            or t.h3_adapter_prompt_only
            or bool(t.h3_overlay_weights)
            or t.crepa
            or (t.network_dropout is not None and t.network_dropout != 0)
            or any(
                item.strip().lower().startswith(("dropout=", "rank_dropout=", "module_dropout="))
                and item.split("=", 1)[1].strip() not in ("0", "0.0")
                for item in network_args
            )
        )
        if t.h3_repair_reference is not None and repair_conflicts:
            h3_error("h3_repair_reference", "Repair conflicts with another target-changing or auxiliary H3 objective.")
        if t.h3_repair_reference == "empty" and t.h3_repair_reference_weight != 0:
            h3_error("h3_repair_reference_weight", "Empty repair requires reference weight 0.")
        if t.h3_repair_reference_weight < 0 or t.h3_repair_null_anchor_weight < 0:
            h3_error("h3_repair_reference_weight", "Repair reference and null-anchor weights must be non-negative.")
        if t.h3_repair_reference != "caption" and (t.h3_repair_caption_anchors != 4 or t.h3_repair_caption_probability != 1):
            h3_error("h3_repair_caption_anchors", "Caption anchor controls require caption repair.")
        if t.h3_repair_caption_anchors < 1:
            h3_error("h3_repair_caption_anchors", "Caption repair requires at least one anchor.")
        if not 0 < t.h3_repair_caption_probability <= 1:
            h3_error("h3_repair_caption_probability", "Caption repair probability must lie in (0, 1].")
        if not 0 <= t.h3_repair_preservation_probability < 1:
            h3_error("h3_repair_preservation_probability", "Repair preservation probability must lie in [0, 1).")
        if t.h3_field_preservation_weight < 0 or t.h3_field_preservation_steps < 0:
            h3_error("h3_field_preservation_weight", "Field preservation weight and steps must be non-negative.")
        if t.h3_field_preservation_steps and t.h3_field_preservation_weight <= 0:
            h3_error("h3_field_preservation_steps", "A field-preservation window requires a positive weight.")
        if t.h3_field_preservation_weight > 0 and t.h3_adapter_prompt_only:
            h3_error("h3_field_preservation_weight", "Field preservation requires live prompt and empty adapter branches.")
        classic_staged = bool(t.blocks_to_swap and not t.block_swap_h2d_only and t.h3_fused_backward_pass)
        if classic_staged and (
            t.h3_field_preservation_weight > 0
            or (t.h3_repair_reference is not None and (t.h3_repair_reference_weight > 0 or t.h3_repair_null_anchor_weight > 0))
        ):
            h3_error("h3_fused_backward_pass", "Classic block-swap staged objectives cannot use fused backward updates.")
        if t.h3_projection_scale is not None and (not math.isfinite(t.h3_projection_scale) or t.h3_projection_scale <= 0):
            h3_error("h3_projection_scale", "Projection scale must be finite and greater than zero.")
        if t.h3_projection_scale is not None and (
            t.h3_guidance_distillation_scale is not None
            or bool(t.h3_guidance_scale_range)
            or t.h3_rollout_supervision
            or t.h3_two_teacher_loss_weight > 0
        ):
            h3_error("h3_projection_scale", "Projection conflicts with another replacement objective.")
        replacements = sum(
            (
                t.h3_projection_scale is not None,
                t.h3_repair_reference is not None,
                t.h3_reamplify_scale is not None,
                getattr(t, "h3_teacher_matching", False),
                t.h3_sparse_teacher_only,
            )
        )
        if replacements > 1:
            h3_error("h3_projection_scale", "Choose only one H3 replacement objective.")
        if t.h3_projection_scale is not None and t.base_weights and not t.h3_base_weights_runtime_attach:
            h3_error("h3_projection_scale", "Projection requires the unmodified checkpoint; merged base weights are incompatible.")
        if t.h3_reamplify_after < 0 or not 0 < t.h3_reamplify_probability <= 1:
            h3_error("h3_reamplify_probability", "Re-amplification needs a non-negative boundary and probability in (0, 1].")
        if t.h3_reamplify_scale is not None:
            try:
                parse_reamplify_schedule(t.h3_reamplify_scale)
            except ValueError as error:
                h3_error("h3_reamplify_scale", str(error))
            reamplify_conflicts = (
                t.h3_guidance_distillation_scale is not None
                or bool(t.h3_guidance_scale_range)
                or t.h3_rollout_supervision
                or bool(getattr(t, "h3_teacher_matching", False))
                or t.h3_two_teacher_loss_weight > 0
                or t.h3_sparse_teacher_only
                or t.h3_caption_dropout_rate > 0
                or bool(t.base_weights and not t.h3_base_weights_runtime_attach)
            )
            if reamplify_conflicts:
                h3_error(
                    "h3_reamplify_scale", "Re-amplification conflicts with another replacement objective or merged base weights."
                )
            if t.network_module and t.network_module not in (
                "networks.lora_minimax_h3",
                "musubi_tuner.networks.lora_minimax_h3",
            ):
                h3_error("h3_reamplify_scale", "Re-amplification requires the stock MiniMax H3 LoRA network.")
            if any(
                item.strip().lower().startswith("sds=") and item.split("=", 1)[1].strip().lower() in ("true", "1")
                for item in network_args
            ):
                h3_error("h3_reamplify_scale", "Re-amplification does not support SDS-LoRA.")
        if t.h3_reamplify_scale is None and (t.h3_reamplify_after != 0 or t.h3_reamplify_probability != 1):
            h3_error("h3_reamplify_scale", "Re-amplification schedule controls require a scale.")
        if (
            t.h3_reamplify_scale is not None
            and t.h3_reamplify_after == 0
            and not (t.h3_overlay_weights or (t.h3_base_weights_runtime_attach and t.base_weights))
        ):
            h3_error("h3_reamplify_after", "A zero-step boundary requires an overlay or runtime-attached base weights.")
        if t.h3_reamplify_scale == "auto":
            if t.h3_reamplify_after <= 0 or not t.h3_validation_field_probe:
                h3_error("h3_reamplify_scale", "Automatic re-amplification requires a positive boundary and field probe.")
            if t.validation_min_timestep != 0 or t.validation_max_timestep != 1000:
                h3_error("h3_reamplify_scale", "Automatic re-amplification requires validation timesteps 0 through 1000.")
            if t.h3_validate_ema or (t.h3_overlay_weights and t.h3_validate_without_overlay):
                h3_error("h3_reamplify_scale", "Automatic re-amplification measures the live composed adapter.")
        inactive = t.h3_rollout_inactive_supervision != "off"
        if inactive and not t.h3_rollout_supervision:
            h3_error("h3_rollout_inactive_supervision", "Inactive supervision requires rollout supervision.")
        if not inactive and (t.h3_rollout_inactive_weight != 1 or t.h3_rollout_inactive_probability != 1):
            h3_error("h3_rollout_inactive_supervision", "Inactive rollout weight and probability require a supervision mode.")
        if t.h3_rollout_inactive_weight <= 0 or not 0 < t.h3_rollout_inactive_probability <= 1:
            h3_error("h3_rollout_inactive_weight", "Inactive rollout weight must be positive and probability in (0, 1].")
        match_controls = (
            t.h3_rollout_teacher_match_sigma_max != 0.75
            or t.h3_rollout_teacher_match_dc_weight != 1
            or t.h3_rollout_teacher_match_mag_weight != 1
            or t.h3_rollout_teacher_match_preservation_weight != 1
        )
        if match_controls and t.h3_rollout_inactive_supervision != "teacher_match":
            h3_error("h3_rollout_inactive_supervision", "Teacher-match controls require teacher_match supervision.")
        if t.h3_rollout_inactive_supervision == "teacher_match" and (
            not 0 <= t.h3_rollout_teacher_match_sigma_max <= 1
            or t.h3_rollout_teacher_match_dc_weight < 0
            or t.h3_rollout_teacher_match_mag_weight < 0
            or t.h3_rollout_teacher_match_preservation_weight <= 0
        ):
            h3_error("h3_rollout_teacher_match_sigma_max", "Teacher-match controls are outside their supported ranges.")
        if t.h3_rollout_inactive_supervision == "teacher_match" and (
            t.h3_guidance_distillation_scale is not None or bool(t.h3_guidance_scale_range)
        ):
            h3_error("h3_rollout_inactive_supervision", "Teacher-match supervision conflicts with guidance distillation.")
        if t.h3_rollout_inactive_supervision == "teacher_gap" and t.h3_adapter_prompt_only:
            h3_error("h3_rollout_inactive_supervision", "Teacher-gap supervision requires live prompt and empty branches.")
        if classic_staged and t.h3_rollout_supervision:
            h3_error("h3_fused_backward_pass", "Classic block-swap rollout staging cannot use fused backward updates.")
        if t.h3_teacher_ema_decay != 0 and not (0 < t.h3_teacher_ema_decay < 1 and inactive and t.h3_rollout_supervision):
            h3_error("h3_teacher_ema_decay", "Teacher EMA requires privileged inactive supervision and decay in (0, 1).")
        if t.h3_teacher_ema_decay != 0 and (
            (t.network_module and t.network_module not in ("networks.lora_minimax_h3", "musubi_tuner.networks.lora_minimax_h3"))
            or any(
                item.strip().lower().startswith("sds=") and item.split("=", 1)[1].strip().lower() in ("true", "1")
                for item in network_args
            )
        ):
            h3_error("h3_teacher_ema_decay", "Teacher EMA requires the stock non-SDS MiniMax H3 LoRA network.")
        if t.h3_base_weights_runtime_attach and not _has_text(t.base_weights):
            h3_error("h3_base_weights_runtime_attach", "Runtime base attachment requires at least one base-weight adapter.")
        if t.h3_base_weights_runtime_attach:
            base_weights = _normalized_cli_args(t.base_weights)
            multipliers = _normalized_cli_args(t.base_weights_multiplier)
            if len(multipliers) > len(base_weights):
                h3_error("base_weights_multiplier", "Runtime base multipliers cannot outnumber base-weight adapters.")
            try:
                if any(not math.isfinite(float(value)) for value in multipliers):
                    raise ValueError
            except ValueError:
                h3_error("base_weights_multiplier", "Runtime base multipliers must be finite numbers.")
        if t.h3_sparse_router:
            if effective_training.h3_training_mode != "ref2va":
                h3_error("h3_sparse_router", "The learned sparse router requires Ref2VA training.")
            if t.h3_sparse_exact_blocks <= 0 or t.h3_sparse_temporal_radius < 0:
                h3_error("h3_sparse_exact_blocks", "Sparse exact blocks must be positive and temporal radius non-negative.")
            if t.h3_int8_attention != "off" or t.h3_checkpoint_keep != "none" or t.h3_varlen_padding or t.h3_guide_specs:
                h3_error(
                    "h3_sparse_router",
                    "The learned sparse router conflicts with attention, checkpoint, padding, or guide controls.",
                )
            if (
                t.h3_block_sparse_kv_fraction != 0
                or t.h3_block_sparse_threshold != 0
                or t.h3_block_sparse_start_block != 0
                or t.h3_block_sparse_block_shape is not None
            ):
                h3_error("h3_sparse_router", "The learned sparse router conflicts with fixed block-sparse attention controls.")
        if t.h3_sparse_teacher_loss_weight < 0:
            h3_error("h3_sparse_teacher_loss_weight", "Sparse-teacher loss weight must be non-negative.")
        if t.h3_sparse_teacher_loss_weight > 0 and not t.h3_sparse_router:
            h3_error("h3_sparse_teacher_loss_weight", "Sparse-teacher loss requires a learned sparse router.")
        if t.h3_sparse_teacher_only and t.h3_sparse_teacher_loss_weight <= 0:
            h3_error("h3_sparse_teacher_only", "Sparse-teacher-only mode requires a positive sparse-teacher loss.")
        if t.h3_sparse_teacher_eval_only and not t.h3_sparse_teacher_only:
            h3_error("h3_sparse_teacher_eval_only", "Sparse-teacher evaluation requires sparse-teacher-only mode.")
        if t.h3_sparse_teacher_budgets and t.h3_sparse_teacher_loss_weight <= 0:
            h3_error("h3_sparse_teacher_budgets", "Sparse-teacher budgets require a positive sparse-teacher loss.")
        if t.h3_sparse_teacher_budgets:
            try:
                budgets = tuple(int(piece.strip()) for piece in t.h3_sparse_teacher_budgets.split(",") if piece.strip())
                if not budgets or any(budget <= 0 for budget in budgets):
                    raise ValueError
            except ValueError:
                h3_error("h3_sparse_teacher_budgets", "Sparse-teacher budgets must be positive comma-separated integers.")
        if t.h3_sparse_teacher_eval_only and (
            t.h3_guidance_distillation_scale is not None
            or bool(t.h3_guidance_scale_range)
            or t.h3_base_preservation_loss_weight > 0
            or t.h3_field_preservation_weight > 0
            or t.h3_dop_loss_weight > 0
            or t.h3_two_teacher_loss_weight > 0
            or t.h3_guidance_null_anchor_weight > 0
            or t.h3_rollout_supervision
            or t.h3_repair_reference is not None
            or t.crepa
        ):
            h3_error("h3_sparse_teacher_eval_only", "Sparse-teacher evaluation conflicts with other H3 objectives.")
        if t.h3_sparse_teacher_budget_offset < 0:
            h3_error("h3_sparse_teacher_budget_offset", "Sparse-teacher budget offset must be non-negative.")
        if t.h3_training_type == "learned_context" and any(
            getattr(t, field) != type(t).model_fields[field].default
            for field in new_float_controls
            + (
                "h3_field_preservation_steps",
                "h3_repair_reference",
                "h3_repair_scale",
                "h3_repair_caption_anchors",
                "h3_repair_sigma_weight",
                "h3_repair_target_multiplier",
                "h3_reamplify_scale",
                "h3_reamplify_after",
                "h3_rollout_inactive_supervision",
                "h3_base_weights_runtime_attach",
                "h3_sparse_router",
                "h3_sparse_exact_blocks",
                "h3_sparse_temporal_radius",
                "h3_sparse_data_path",
                "h3_sparse_teacher_only",
                "h3_sparse_teacher_eval_only",
                "h3_sparse_teacher_budgets",
                "h3_sparse_teacher_budget_offset",
            )
        ):
            h3_error("h3_training_type", "These H3 adapter objectives require LoRA training.")
        if t.h3_training_type == "learned_context":
            has_prompt_initializer = _has_text(t.h3_learned_context_init_prompt)
            has_checkpoint_initializer = _has_text(t.h3_learned_context_init)
            if has_prompt_initializer == has_checkpoint_initializer:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_learned_context_init_prompt",
                        "Choose exactly one learned-context initializer: a prompt or an existing context checkpoint.",
                        label="Learned Context Initializer",
                        page="training",
                    )
                )
            if has_prompt_initializer:
                if not _has_text(config.caching.h3_text_encoder):
                    errors.append(
                        _make_issue(
                            "error",
                            "caching.h3_text_encoder",
                            "Prompt initialization requires a Qwen3-VL text encoder.",
                            label="H3 Text Encoder",
                            page="caching",
                        )
                    )
                if config.caching.h3_text_encoder_blocks_to_stream and config.caching.h3_text_encoder_quantization in {
                    "int8",
                    "nf4",
                }:
                    errors.append(
                        _make_issue(
                            "error",
                            "caching.h3_text_encoder_blocks_to_stream",
                            "Qwen block streaming supports BF16 and pre-quantized NVFP4/AWQ, not bitsandbytes INT8/NF4.",
                            label="H3 Text Encoder Blocks to Stream",
                            page="caching",
                        )
                    )
            context_lr = float(t.h3_learned_context_learning_rate)
            if not math.isfinite(context_lr) or context_lr <= 0:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_learned_context_learning_rate",
                        "Learned-context learning rate must be finite and greater than zero.",
                        label="Learned Context Learning Rate",
                        page="training",
                    )
                )
            if t.save_precision in {"fp16"}:
                errors.append(
                    _make_issue(
                        "error",
                        "training.save_precision",
                        "H3 learned contexts can be saved as BF16 or FP32, not FP16.",
                        label="Save Precision",
                        page="training",
                    )
                )
        if t.split_attn:
            errors.append(
                _make_issue(
                    "error",
                    "training.split_attn",
                    "MiniMax H3 training does not support split attention.",
                    label="Split Attention",
                    page="training",
                )
            )
        selected_attention_backends = sum(bool(value) for value in (t.sdpa, t.flash_attn, t.flash3, t.flash4))
        if selected_attention_backends > 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.flash_attn",
                    "Choose one H3 attention backend: SDPA or FlashAttention 2, 3, or 4.",
                    label="H3 Attention Backend",
                    page="training",
                )
            )
        if t.h3_fused_backward_pass and (t.optimizer_type or "").lower() != "adafactor":
            errors.append(
                _make_issue("error", "training.h3_fused_backward_pass", "H3 fused backward requires Adafactor.", page="training")
            )
        if t.h3_fused_backward_pass and t.max_grad_norm != 0:
            errors.append(
                _make_issue("error", "training.max_grad_norm", "H3 fused backward requires max grad norm 0.", page="training")
            )
        if t.h3_fused_backward_pass and (_accelerate_num_processes(t.accelerate_extra_args) or 1) != 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_fused_backward_pass",
                    "H3 fused backward currently supports one process only.",
                    page="training",
                )
            )
        if t.h3_adafactor_triton and not t.h3_fused_backward_pass:
            errors.append(
                _make_issue(
                    "error", "training.h3_adafactor_triton", "Triton Adafactor requires H3 fused backward.", page="training"
                )
            )
        if t.int8_convrot_base and (t.fp8_base or t.fp8_scaled):
            message = "MiniMax H3 INT8 ConvRot and FP8 base loading are mutually exclusive."
            errors.append(
                _make_issue("error", "training.int8_convrot_base", message, label="Pruned INT8 ConvRot Base", page="training")
            )
            errors.append(_make_issue("error", "training.fp8_base", message, label="FP8 Base", page="training"))
        guidance_range: tuple[float, float] | None = None
        if t.h3_guidance_scale_range:
            pieces = [piece.strip() for piece in str(t.h3_guidance_scale_range).split(",")]
            try:
                bounds = tuple(float(piece) for piece in pieces)
            except ValueError:
                bounds = ()
            if len(bounds) != 2 or not all(math.isfinite(bound) for bound in bounds):
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_guidance_scale_range",
                        "H3 guidance scale range must be two finite numbers, 'LOWER,UPPER'.",
                        label="H3 Guidance Scale Range",
                        page="training",
                    )
                )
            elif bounds[0] <= 1.0 or bounds[0] > bounds[1]:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_guidance_scale_range",
                        "H3 guidance scale range must satisfy 1 < LOWER <= UPPER.",
                        label="H3 Guidance Scale Range",
                        page="training",
                    )
                )
            else:
                guidance_range = (bounds[0], bounds[1])
            if t.h3_guidance_distillation_scale is not None:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_guidance_scale_range",
                        "H3 guidance scale range replaces the single distillation scale; set one, not both.",
                        label="H3 Guidance Scale Range",
                        page="training",
                    )
                )
        overlay_multiplier = float(t.h3_overlay_weights_multiplier)
        if not math.isfinite(overlay_multiplier):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_overlay_weights_multiplier",
                    "H3 overlay weights multiplier must be finite.",
                    label="H3 Overlay Weights Multiplier",
                    page="training",
                )
            )
        elif overlay_multiplier != 1.0 and not t.h3_overlay_weights:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_overlay_weights_multiplier",
                    "H3 overlay weights multiplier requires an overlay LoRA path.",
                    label="H3 Overlay Weights Multiplier",
                    page="training",
                )
            )
        if t.h3_overlay_training_only and not t.h3_overlay_weights:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_overlay_training_only",
                    "H3 training-only overlay mode requires an overlay LoRA path.",
                    label="H3 Overlay Training Only",
                    page="training",
                )
            )
        if t.h3_validate_without_overlay and t.base_weights:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_validate_without_overlay",
                    "Validating without the overlay measures against the stock checkpoint and cannot be combined with base weights.",
                    label="H3 Validate Without Overlay",
                    page="training",
                )
            )
        if t.h3_validate_without_overlay and not t.h3_overlay_training_only:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_validate_without_overlay",
                    "Validating without the overlay requires H3 training-only overlay mode.",
                    label="H3 Validate Without Overlay",
                    page="training",
                )
            )
        if (
            t.h3_overlay_training_only
            and not t.h3_validate_without_overlay
            and (t.h3_validation_field_probe or t.h3_validation_rollout_probe > 0)
        ):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_overlay_training_only",
                    "H3 training-only overlay mode needs Validate Without Overlay to use validation field or rollout probes.",
                    label="H3 Overlay Training Only",
                    page="training",
                )
            )
        if t.h3_guidance_distillation_scale is not None or guidance_range is not None:
            scale = (
                float(t.h3_guidance_distillation_scale) if t.h3_guidance_distillation_scale is not None else sum(guidance_range) / 2
            )
            if not math.isfinite(scale) or scale <= 1.0:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_guidance_distillation_scale",
                        "H3 guidance distillation scale must be finite and greater than 1.",
                        label="H3 Guidance Distillation Scale",
                        page="training",
                    )
                )
            if not config.caching.h3_cache_guidance_empty:
                errors.append(
                    _make_issue(
                        "error",
                        "caching.h3_cache_guidance_empty",
                        "H3 guidance training requires cached empty-text conditioning.",
                        label="H3 Cache Guidance Empty",
                        page="caching",
                    )
                )
            if float(t.network_dropout or 0.0) > 0:
                errors.append(
                    _make_issue(
                        "error",
                        "training.network_dropout",
                        "H3 guidance-consistent training cannot replay neuron dropout across different prompt lengths. Use rank or module dropout instead.",
                        label="Network Dropout",
                        page="training",
                    )
                )
        preservation_weight = float(t.h3_base_preservation_loss_weight)
        if not math.isfinite(preservation_weight) or preservation_weight < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_base_preservation_loss_weight",
                    "H3 base preservation loss weight must be finite and non-negative.",
                    label="H3 Base Preservation Loss Weight",
                    page="training",
                )
            )
        preservation_probability = float(t.h3_base_preservation_probability)
        if not math.isfinite(preservation_probability) or not 0 < preservation_probability <= 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_base_preservation_probability",
                    "H3 base preservation probability must be finite and lie in (0, 1].",
                    label="H3 Base Preservation Probability",
                    page="training",
                )
            )
        dop_weight = float(t.h3_dop_loss_weight)
        if not math.isfinite(dop_weight) or dop_weight < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_dop_loss_weight",
                    "H3 DOP loss weight must be finite and non-negative.",
                    label="H3 DOP Loss Weight",
                    page="training",
                )
            )
        dop_probability = float(t.h3_dop_probability)
        if not math.isfinite(dop_probability) or not 0 < dop_probability <= 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_dop_probability",
                    "H3 DOP probability must be finite and lie in (0, 1].",
                    label="H3 DOP Probability",
                    page="training",
                )
            )
        two_teacher_weight = float(t.h3_two_teacher_loss_weight)
        if not math.isfinite(two_teacher_weight) or two_teacher_weight < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_two_teacher_loss_weight",
                    "H3 two-teacher loss weight must be finite and non-negative.",
                    label="H3 Two-Teacher Loss Weight",
                    page="training",
                )
            )
        elif two_teacher_weight > 0:
            if int(t.h3_two_teacher_snapshot_step or 0) < 0:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_two_teacher_snapshot_step",
                        "H3 two-teacher snapshot step must not be negative.",
                        label="H3 Two-Teacher Snapshot Step",
                        page="training",
                    )
                )
            if t.h3_two_teacher_snapshot_step and t.h3_two_teacher_weights.strip():
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_two_teacher_snapshot_step",
                        "H3 two-teacher distillation takes one teacher: the snapshot step trains its own, so clear "
                        "the teacher LoRA path.",
                        label="H3 Two-Teacher Snapshot Step",
                        page="training",
                    )
                )
            if not t.h3_two_teacher_snapshot_step and not t.h3_two_teacher_weights.strip():
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_two_teacher_weights",
                        "H3 two-teacher distillation requires the concept teacher's LoRA.",
                        label="H3 Two-Teacher Weights",
                        page="training",
                    )
                )
            if not t.h3_dop_trigger.strip() or t.h3_dop_caption_mode != "bare":
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_two_teacher_loss_weight",
                        "H3 two-teacher distillation needs a trigger-free text cache: set the DOP trigger and the bare caption mode.",
                        label="H3 Two-Teacher Loss Weight",
                        page="training",
                    )
                )
            if effective_training.h3_training_mode in {"ref2va", "ref2va_omni"}:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_two_teacher_loss_weight",
                        "H3 two-teacher distillation is not supported for Ref2VA.",
                        label="H3 Two-Teacher Loss Weight",
                        page="training",
                    )
                )
            # Under the snapshot step these two are the acquisition phase and stand
            # down when the teacher is frozen, so only the single-phase form rejects
            # them; this mirrors the trainer's own rule.
            rejected = [("h3_adapter_prompt_only", "prompt-only adapter forwards")]
            if not t.h3_two_teacher_snapshot_step:
                rejected.append(("h3_rollout_supervision", "rollout supervision"))
            for field, what in rejected:
                if getattr(t, field, False):
                    errors.append(
                        _make_issue(
                            "error",
                            "training.h3_two_teacher_loss_weight",
                            f"H3 two-teacher distillation does not combine with {what}.",
                            label="H3 Two-Teacher Loss Weight",
                            page="training",
                        )
                    )
            if t.h3_guidance_distillation_scale is not None and not t.h3_two_teacher_snapshot_step:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_two_teacher_loss_weight",
                        "H3 two-teacher distillation does not combine with guidance distillation.",
                        label="H3 Two-Teacher Loss Weight",
                        page="training",
                    )
                )
            if config.caching.h3_dop_trigger != t.h3_dop_trigger or config.caching.h3_dop_caption_mode != t.h3_dop_caption_mode:
                errors.append(
                    _make_issue(
                        "error",
                        "caching.h3_dop_trigger",
                        "The cached trigger and caption mode must match the ones two-teacher distillation trains with.",
                        label="H3 DOP Trigger",
                        page="caching",
                    )
                )
        for name, label in (
            ("h3_two_teacher_multiplier", "H3 Two-Teacher Multiplier"),
            ("h3_two_teacher_bare_weight", "H3 Two-Teacher Bare Weight"),
            ("h3_two_teacher_data_weight", "H3 Two-Teacher Data Weight"),
        ):
            value = float(getattr(t, name))
            if not math.isfinite(value) or value < 0:
                errors.append(
                    _make_issue(
                        "error",
                        f"training.{name}",
                        f"{label} must be finite and non-negative.",
                        label=label,
                        page="training",
                    )
                )
        two_teacher_sigma_min = float(t.h3_two_teacher_sigma_min)
        if not math.isfinite(two_teacher_sigma_min) or not 0 <= two_teacher_sigma_min < 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_two_teacher_sigma_min",
                    "H3 two-teacher sigma minimum must be finite and lie in [0, 1).",
                    label="H3 Two-Teacher Sigma Minimum",
                    page="training",
                )
            )
        dop_sigma_min = float(t.h3_dop_sigma_min)
        if not math.isfinite(dop_sigma_min) or not 0 <= dop_sigma_min < 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_dop_sigma_min",
                    "H3 DOP sigma minimum must be finite and lie in [0, 1).",
                    label="H3 DOP Sigma Minimum",
                    page="training",
                )
            )
        if dop_weight > 0:
            bare_mode = t.h3_dop_caption_mode == "bare"
            if not t.h3_dop_trigger.strip() or (not bare_mode and not t.h3_dop_class_prompt.strip()):
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_dop_trigger",
                        "H3 DOP requires a trigger, and a class prompt unless the caption mode is bare.",
                        label="H3 DOP Trigger",
                        page="training",
                    )
                )
            if effective_training.h3_training_mode in {"ref2va", "ref2va_omni"}:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_dop_loss_weight",
                        "H3 DOP is not supported for Ref2VA.",
                        label="H3 DOP Loss Weight",
                        page="training",
                    )
                )
            if (
                config.caching.h3_dop_trigger != t.h3_dop_trigger
                or config.caching.h3_dop_class_prompt != t.h3_dop_class_prompt
                or config.caching.h3_dop_caption_mode != t.h3_dop_caption_mode
            ):
                errors.append(
                    _make_issue(
                        "error",
                        "caching.h3_dop_trigger",
                        "The H3 text-cache DOP trigger, class prompt and caption mode must match training.",
                        label="H3 DOP Cache",
                        page="caching",
                    )
                )
        guidance_probability = float(t.h3_guidance_distillation_probability)
        if not math.isfinite(guidance_probability) or not 0 < guidance_probability <= 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_guidance_distillation_probability",
                    "H3 guidance distillation probability must be finite and lie in (0, 1].",
                    label="H3 Guidance Distillation Probability",
                    page="training",
                )
            )
        elif guidance_probability < 1 and t.h3_guidance_distillation_scale is None and not t.h3_guidance_scale_range:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_guidance_distillation_probability",
                    "H3 guidance distillation probability requires a guidance distillation scale.",
                    label="H3 Guidance Distillation Probability",
                    page="training",
                )
            )
        if t.h3_guidance_distillation_scale is None and not t.h3_guidance_scale_range:
            if t.h3_guidance_null_source != "live":
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_guidance_null_source",
                        "H3 guidance null source requires a guidance distillation scale.",
                        label="H3 Guidance Null Source",
                        page="training",
                    )
                )
            if t.h3_guidance_cfg_zero:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_guidance_cfg_zero",
                        "H3 guidance CFG-Zero rescaling requires a guidance distillation scale.",
                        label="H3 Guidance CFG Zero",
                        page="training",
                    )
                )
        if t.h3_null_anchor_reuse_empty and (
            t.h3_guidance_distillation_scale is None
            or t.h3_guidance_null_source != "frozen"
            or t.h3_guidance_null_anchor_weight <= 0
        ):
            warnings.append(
                _make_issue(
                    "warning",
                    "training.h3_null_anchor_reuse_empty",
                    "Null-anchor empty reuse has no effect without guidance, a frozen null source, and a positive null-anchor weight.",
                    label="Reuse Empty Null Anchor",
                    page="training",
                )
            )
        if t.h3_null_anchor_shared_draws and t.h3_guidance_null_anchor_weight <= 0:
            warnings.append(
                _make_issue(
                    "warning",
                    "training.h3_null_anchor_shared_draws",
                    "Shared null-anchor draws have no effect without a positive null-anchor weight.",
                    label="Shared Null-Anchor Draws",
                    page="training",
                )
            )
        if t.h3_fuse_frozen_teachers and (
            (t.h3_guidance_distillation_scale is None and not t.h3_guidance_scale_range)
            or t.h3_guidance_null_source != "frozen"
            or preservation_weight <= 0
        ):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_fuse_frozen_teachers",
                    "Fused H3 teachers require frozen null guidance and active base preservation.",
                    label="Fuse Frozen H3 Teachers",
                    page="training",
                )
            )
        spatial_density_jitter = float(t.h3_spatial_density_jitter)
        if not math.isfinite(spatial_density_jitter) or spatial_density_jitter < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_spatial_density_jitter",
                    "H3 spatial density jitter must be finite and non-negative.",
                    label="H3 Spatial Density Jitter",
                    page="training",
                )
            )
        modality_loss_weights = (
            ("h3_video_loss_weight", float(t.h3_video_loss_weight), "H3 Video Loss Weight"),
            ("h3_audio_loss_weight", float(t.h3_audio_loss_weight), "H3 Audio Loss Weight"),
        )
        for field, value, label in modality_loss_weights:
            if not math.isfinite(value) or value < 0:
                errors.append(
                    _make_issue(
                        "error",
                        f"training.{field}",
                        f"{label} must be finite and non-negative.",
                        label=label,
                        page="training",
                    )
                )
        if all(math.isfinite(value) and value == 0 for _, value, _ in modality_loss_weights):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_video_loss_weight",
                    "At least one H3 modality loss weight must be positive.",
                    label="H3 Modality Loss Weights",
                    page="training",
                )
            )
        if t.h3_observed_modality == "video" and t.h3_audio_loss_weight == 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_audio_loss_weight",
                    "Video-observed H3 training generates audio and requires a positive audio loss weight.",
                    label="H3 Audio Loss Weight",
                    page="training",
                )
            )
        if t.h3_observed_modality == "audio" and t.h3_video_loss_weight == 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_video_loss_weight",
                    "Audio-observed H3 training generates video and requires a positive video loss weight.",
                    label="H3 Video Loss Weight",
                    page="training",
                )
            )
        focus_probability = float(t.h3_timestep_focus_probability)
        if not 0.0 <= focus_probability <= 1.0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_timestep_focus_probability",
                    "H3 timestep focus probability must be between 0 and 1.",
                    label="H3 Timestep Focus Probability",
                    page="training",
                )
            )
        if focus_probability > 0:
            if not 0.0 <= t.h3_timestep_focus_min < t.h3_timestep_focus_max <= 1.0:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_timestep_focus_min",
                        "H3 timestep focus must satisfy 0 <= minimum < maximum <= 1.",
                        label="H3 Timestep Focus Band",
                        page="training",
                    )
                )
            if t.h3_timestep_sampling != "uniform":
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_timestep_sampling",
                        "H3 timestep focus requires uniform timestep sampling.",
                        label="H3 Timestep Sampling",
                        page="training",
                    )
                )
            if t.min_timestep is not None or t.max_timestep is not None:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_timestep_focus_probability",
                        "H3 timestep focus cannot be combined with minimum or maximum timestep clipping.",
                        label="H3 Timestep Focus Probability",
                        page="training",
                    )
                )
        for field, value, label in (
            ("h3_frame_sigma_jitter", t.h3_frame_sigma_jitter, "H3 Frame Sigma Jitter"),
            ("h3_caption_dropout_rate", t.h3_caption_dropout_rate, "H3 Caption Dropout"),
        ):
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0 or numeric > 1:
                errors.append(
                    _make_issue(
                        "error",
                        f"training.{field}",
                        f"{label} must be finite and lie in [0, 1].",
                        label=label,
                        page="training",
                    )
                )
        if t.h3_caption_dropout_rate > 0 and not config.caching.h3_cache_guidance_empty:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_cache_guidance_empty",
                    "H3 caption dropout requires cached empty-text conditioning.",
                    label="H3 Cache Guidance Empty",
                    page="caching",
                )
            )
        if (t.h3_mask_mode != "off" or t.h3_mask_audio) and not (0 < t.h3_mask_min_fraction <= t.h3_mask_max_fraction <= 1):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_mask_min_fraction",
                    "H3 mask fractions must satisfy 0 <= minimum <= maximum <= 1.",
                    label="H3 Mask Fractions",
                    page="training",
                )
            )
        if t.h3_keyframe_anchors and t.h3_keyframe_random_count:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_keyframe_random_count",
                    "Choose explicit H3 keyframe anchors or a random count, not both.",
                    label="H3 Keyframes",
                    page="training",
                )
            )
        if t.h3_keyframe_random_count < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_keyframe_random_count",
                    "H3 random keyframe count cannot be negative.",
                    label="H3 Random Keyframes",
                    page="training",
                )
            )
        guide_specs = getattr(t, "h3_guide_specs", "")
        keyframes = bool(t.h3_keyframe_anchors or t.h3_keyframe_random_count or guide_specs)
        if guide_specs:
            malformed = []
            for guide in guide_specs.split(";"):
                fields = [field.strip() for field in guide.split(":")]
                if len(fields) != 3 or any(not field.lstrip("-").isdigit() for field in fields):
                    malformed.append(guide)
                    continue
                _, video_length, audio_length = (int(field) for field in fields)
                if video_length < 0 or audio_length < 0 or not (video_length or audio_length):
                    malformed.append(guide)
            if malformed:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_guide_specs",
                        "H3 guides must use START:VIDEO_LATENTS:AUDIO_LATENTS with non-negative, non-empty streams.",
                        label="H3 Guide Spans",
                        page="training",
                    )
                )
            if effective_training.h3_training_mode == "fl2va":
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_training_mode",
                        "H3 video/audio guide spans require Ref2VA or Ref2VA-Omni training.",
                        label="H3 Training Mode",
                        page="training",
                    )
                )
        extension = bool(t.h3_extension_video_frames or t.h3_extension_audio_latents)
        masking = bool(t.h3_mask_mode != "off" or t.h3_mask_audio)
        if keyframes and extension:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_keyframe_anchors",
                    "H3 keyframes and extension both claim observed rows; enable only one.",
                    label="H3 Conditioning",
                    page="training",
                )
            )
        if keyframes and masking:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_keyframe_anchors",
                    "H3 keyframes and masked conditioning both claim observed rows; enable only one.",
                    label="H3 Conditioning",
                    page="training",
                )
            )
        mask_probability = float(t.h3_mask_probability)
        extension_probability = float(t.h3_extension_probability)
        for value, field, label in (
            (mask_probability, "training.h3_mask_probability", "H3 Mask Probability"),
            (extension_probability, "training.h3_extension_probability", "H3 Extension Probability"),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                errors.append(
                    _make_issue("error", field, f"{label} must be finite and lie in [0, 1].", label=label, page="training")
                )
        if mask_probability < 1.0 and not masking:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_mask_probability",
                    "H3 mask probability requires a mask mode or masked audio.",
                    label="H3 Mask Probability",
                    page="training",
                )
            )
        if extension_probability < 1.0 and not extension:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_extension_probability",
                    "H3 extension probability requires an extension context length.",
                    label="H3 Extension Probability",
                    page="training",
                )
            )
        if extension and masking:
            # They may share a run only when a per-step draw picks at most one.
            if mask_probability >= 1.0 and extension_probability >= 1.0:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_extension_video_frames",
                        "H3 extension and masked conditioning both claim observed rows; enable only one.",
                        label="H3 Conditioning",
                        page="training",
                    )
                )
            elif mask_probability + extension_probability > 1.0:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_mask_probability",
                        "H3 mask and extension probabilities select at most one recipe per step, "
                        "so together they must not exceed 1.",
                        label="H3 Conditioning",
                        page="training",
                    )
                )
        # Dataset-authored masks and the procedural modes are mutually exclusive:
        # the trainer refuses a config that declares one without the other.
        mask_rows = list(config.dataset.datasets or []) + list(config.dataset.validation_datasets or [])
        declared_masks = [e for e in mask_rows if getattr(e, "conditioning_mask_directory", "")]
        if t.h3_mask_mode == "dataset":
            uncovered = [
                e
                for e in mask_rows
                if e.type != "audio" and e.h3_target_modalities != "audio" and not getattr(e, "conditioning_mask_directory", "")
            ]
            if uncovered:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_mask_mode",
                        "H3 dataset mask mode needs a conditioning mask directory on every video or image dataset.",
                        label="H3 Mask Mode",
                        page="training",
                    )
                )
        elif declared_masks:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_mask_mode",
                    "The dataset declares conditioning masks; select the Dataset mask mode to use them.",
                    label="H3 Mask Mode",
                    page="training",
                )
            )
        if keyframes and effective_training.h3_training_mode not in ("fl2va", "ref2va", "ref2va_omni"):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_training_mode",
                    "H3 keyframes require FL2VA or Ref2VA training mode.",
                    label="H3 Training Mode",
                    page="training",
                )
            )
        if (extension or masking) and effective_training.h3_training_mode not in ("fl2va", "ref2va", "ref2va_omni"):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_training_mode",
                    "H3 extension and masked conditioning require FL2VA or Ref2VA training mode.",
                    label="H3 Training Mode",
                    page="training",
                )
            )
        if (
            extension
            and effective_training.h3_training_mode in ("ref2va", "ref2va_omni")
            and t.h3_extension_route != "per_row_sigma"
        ):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_extension_route",
                    "H3 Ref2VA extension requires the per_row_sigma route.",
                    label="H3 Extension Route",
                    page="training",
                )
            )
        if extension or masking:
            accepted_tasks = (
                {"t2va"}
                if effective_training.h3_training_mode == "fl2va"
                else {"ref2va", "ref2va_omni"}
                if effective_training.h3_training_mode in ("ref2va", "ref2va_omni")
                else set()
            )
            if accepted_tasks and effective_cache.task not in accepted_tasks:
                errors.append(
                    _make_issue(
                        "error",
                        "caching.h3_task",
                        "H3 extension and masked conditioning require a cache matching the selected training mode.",
                        label="H3 Conditioning Task",
                        page="caching",
                    )
                )
        if t.h3_frame_sigma_jitter > 0 and (keyframes or extension or masking or t.h3_observed_modality is not None):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_frame_sigma_jitter",
                    "H3 frame sigma jitter cannot be combined with observed-modality, extension, keyframe, or masked conditioning.",
                    label="H3 Frame Sigma Jitter",
                    page="training",
                )
            )
        if t.h3_frame_sigma_jitter > 0 and t.weighting_scheme in {"sigma_sqrt", "cosmap"}:
            errors.append(
                _make_issue(
                    "error",
                    "training.weighting_scheme",
                    "H3 frame sigma jitter does not support per-frame sigma_sqrt or cosmap weighting.",
                    label="H3 Weighting Scheme",
                    page="training",
                )
            )
        if t.h3_sigma_sqrt_max_weight <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_sigma_sqrt_max_weight",
                    "H3 sigma-sqrt maximum weight must be positive.",
                    label="Sigma-sqrt Max Weight",
                    page="training",
                )
            )
        if (t.h3_keyframe_anchors or t.h3_keyframe_random_count or guide_specs) and effective_cache.task not in (
            "t2va",
            "ref2va",
            "ref2va_omni",
        ):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_task",
                    "Custom H3 keyframe anchors require T2VA or Ref2VA caches.",
                    label="H3 Conditioning Task",
                    page="caching",
                )
            )
        if guide_specs and effective_cache.task not in ("ref2va", "ref2va_omni"):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_task",
                    "H3 video/audio guide spans require Ref2VA or Ref2VA-Omni caches.",
                    label="H3 Conditioning Task",
                    page="caching",
                )
            )
        if t.h3_adaln_rank is not None and t.h3_adaln_rank < 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_adaln_rank",
                    "H3 AdaLN rank must be at least 1.",
                    label="H3 AdaLN Rank",
                    page="training",
                )
            )
        if t.h3_image_flow_shift is not None and t.h3_image_flow_shift <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_image_flow_shift",
                    "H3 image flow shift must be positive.",
                    label="H3 Image Flow Shift",
                    page="training",
                )
            )
        for field, value, label in (
            ("h3_shift_video", t.h3_shift_video, "H3 Video Shift"),
            ("h3_shift_audio", t.h3_shift_audio, "H3 Audio Shift"),
        ):
            if not math.isfinite(float(value)) or not 0.01 <= float(value) <= 100.0:
                errors.append(
                    _make_issue(
                        "error",
                        f"training.{field}",
                        f"{label} must be finite and lie in [0.01, 100].",
                        label=label,
                        page="training",
                    )
                )
        if t.h3_extension_video_frames < 0 or t.h3_extension_audio_latents < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_extension_video_frames",
                    "H3 extension context lengths cannot be negative.",
                    label="H3 Extension Context",
                    page="training",
                )
            )
        if t.reference_image_short_edge < 32:
            errors.append(
                _make_issue(
                    "error",
                    "training.reference_image_short_edge",
                    "H3 reference image short edge must be at least 32 pixels.",
                    label="H3 Reference Short Edge",
                    page="training",
                )
            )
        if t.reference_video_short_edge < 16 or t.reference_video_max_pixels < 256:
            errors.append(
                _make_issue(
                    "error",
                    "training.reference_video_short_edge",
                    "H3 reference video sizing must use a short edge of at least 16 and at least 256 pixels.",
                    label="H3 Reference Video Size",
                    page="training",
                )
            )
        if t.h3_attn_auto_dispatch and not t.sdpa:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_attn_auto_dispatch",
                    "H3 attention auto-dispatch requires SDPA.",
                    label="H3 Attention Auto-dispatch",
                    page="training",
                )
            )
        if t.h3_attn_autotune:
            if not t.sdpa:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_attn_autotune",
                        "H3 attention autotune requires SDPA.",
                        label="H3 Attention Autotune",
                        page="training",
                    )
                )
            elif t.h3_attn_auto_dispatch:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_attn_autotune",
                        "H3 attention autotune already probes cuDNN; auto-dispatch is redundant with it.",
                        label="H3 Attention Autotune",
                        page="training",
                    )
                )
        if t.blocks_to_swap is not None and t.blocks_to_swap < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.blocks_to_swap",
                    "H3 blocks to swap cannot be negative.",
                    label="Blocks to Swap",
                    page="training",
                )
            )
        if t.h3_int8_attention != "off" and t.compile:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_int8_attention",
                    "H3 INT8 attention cannot currently be combined with torch.compile.",
                    label="H3 INT8 Attention",
                    page="training",
                )
            )
        if t.h3_convrot_int8 and (t.fp8_base or t.fp8_scaled or t.int8_convrot_base):
            message = (
                "Online H3 ConvRot INT8 requires the BF16 checkpoint and cannot be combined with FP8 or a pruned INT8 checkpoint."
            )
            errors.append(_make_issue("error", "training.h3_convrot_int8", message, label="Online ConvRot INT8", page="training"))
        convrot_int8_active = t.h3_convrot_int8 or t.int8_convrot_base
        if t.h3_convrot_int8_bwd == "int8" and not convrot_int8_active:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_convrot_int8_bwd",
                    "INT8 ConvRot backward requires online or pre-quantized ConvRot INT8 weights.",
                    label="ConvRot Backward",
                    page="training",
                )
            )
        if t.h3_convrot_int8_fwd == "bf16" and not convrot_int8_active:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_convrot_int8_fwd",
                    "BF16 ConvRot forward requires online or pre-quantized ConvRot INT8 weights.",
                    label="ConvRot Forward",
                    page="training",
                )
            )
        if t.h3_convrot_int8_fwd == "bf16" and t.h3_convrot_int8_bwd == "int8":
            message = "BF16 ConvRot forward cannot be combined with INT8 ConvRot backward."
            errors.append(_make_issue("error", "training.h3_convrot_int8_fwd", message, label="ConvRot Forward", page="training"))
            errors.append(_make_issue("error", "training.h3_convrot_int8_bwd", message, label="ConvRot Backward", page="training"))
        if t.h3_convrot_int8_lora_fused and not (
            convrot_int8_active and t.h3_convrot_int8_fwd == "int8" and t.h3_convrot_int8_bwd == "int8"
        ):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_convrot_int8_lora_fused",
                    "Fused ConvRot LoRA requires online or pre-quantized ConvRot weights with INT8 forward and backward.",
                    label="Fused ConvRot LoRA",
                    page="training",
                )
            )
        if t.h3_lora_fused_bf16 and t.h3_training_type == "learned_context":
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_lora_fused_bf16",
                    "Fused BF16 LoRA requires LoRA or slider training.",
                    label="Fused BF16 LoRA",
                    page="training",
                )
            )
        checkpoint_blocks = t.h3_gradient_checkpointing_blocks
        if checkpoint_blocks is not None:
            if not 0 <= checkpoint_blocks <= 50:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_gradient_checkpointing_blocks",
                        "H3 checkpointed blocks must be between 0 and 50.",
                        label="Checkpointed H3 Blocks",
                        page="training",
                    )
                )
            if not t.gradient_checkpointing:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_gradient_checkpointing_blocks",
                        "Checkpointed H3 blocks requires gradient checkpointing.",
                        label="Checkpointed H3 Blocks",
                        page="training",
                    )
                )
            if checkpoint_blocks < 50 and (t.blocks_to_swap or 0) > 0:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_gradient_checkpointing_blocks",
                        "Partial H3 gradient checkpointing cannot be combined with block swap.",
                        label="Checkpointed H3 Blocks",
                        page="training",
                    )
                )
        if t.h3_gradient_checkpointing_swapped:
            if not t.gradient_checkpointing:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_gradient_checkpointing_swapped",
                        "Checkpointing swapped H3 blocks requires gradient checkpointing.",
                        label="Checkpoint Swapped H3 Blocks",
                        page="training",
                    )
                )
            if not (t.blocks_to_swap or 0) > 0:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_gradient_checkpointing_swapped",
                        "Checkpointing swapped H3 blocks requires block swap.",
                        label="Checkpoint Swapped H3 Blocks",
                        page="training",
                    )
                )
            if checkpoint_blocks is not None:
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_gradient_checkpointing_swapped",
                        "Checkpointing swapped H3 blocks cannot be combined with an explicit checkpointed-block count.",
                        label="Checkpoint Swapped H3 Blocks",
                        page="training",
                    )
                )
        if t.h3_gradient_checkpointing_cpu_offload_pin_memory and not (
            t.gradient_checkpointing and t.gradient_checkpointing_cpu_offload
        ):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_gradient_checkpointing_cpu_offload_pin_memory",
                    "Pinned H3 checkpoint offload requires gradient checkpointing and checkpoint CPU offload.",
                    label="Pinned Checkpoint Offload",
                    page="training",
                )
            )
        if t.h3_reusable_activation_offload and not (t.gradient_checkpointing and t.gradient_checkpointing_cpu_offload):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_reusable_activation_offload",
                    "Reusable H3 activation offload requires gradient checkpointing with CPU offload.",
                    label="Reusable Activation Offload",
                    page="training",
                )
            )
        if t.gradient_checkpointing_cpu_offload_dtype != "none":
            # Compression lives at the reusable offloader's pack/unpack boundary,
            # so the plain save-on-CPU path has no hook to apply it.
            if not (t.gradient_checkpointing and t.gradient_checkpointing_cpu_offload):
                errors.append(
                    _make_issue(
                        "error",
                        "training.gradient_checkpointing_cpu_offload_dtype",
                        "Compressed checkpoint offload requires gradient checkpointing with CPU offload.",
                        label="Checkpoint Offload Dtype",
                        page="training",
                    )
                )
            elif not t.h3_reusable_activation_offload:
                errors.append(
                    _make_issue(
                        "error",
                        "training.gradient_checkpointing_cpu_offload_dtype",
                        "Compressed checkpoint offload requires reusable H3 activation offload.",
                        label="Checkpoint Offload Dtype",
                        page="training",
                    )
                )
        if t.discrete_flow_shift != 1.0:
            errors.append(
                _make_issue(
                    "error",
                    "training.discrete_flow_shift",
                    "H3 requires discrete flow shift 1.0; use H3 Video Shift and H3 Audio Shift for modality schedules.",
                    label="Discrete Flow Shift",
                    page="training",
                )
            )
        if t.min_timestep is not None and not 0 <= t.min_timestep <= 999:
            errors.append(
                _make_issue(
                    "error",
                    "training.min_timestep",
                    "H3 minimum timestep must be between 0 and 999.",
                    label="Minimum Timestep",
                    page="training",
                )
            )
        if t.max_timestep is not None and not 1 <= t.max_timestep <= 1000:
            errors.append(
                _make_issue(
                    "error",
                    "training.max_timestep",
                    "H3 maximum timestep must be between 1 and 1000.",
                    label="Maximum Timestep",
                    page="training",
                )
            )
        if t.min_timestep is not None and t.max_timestep is not None and t.min_timestep >= t.max_timestep:
            errors.append(
                _make_issue(
                    "error",
                    "training.max_timestep",
                    "H3 maximum timestep must be greater than the minimum timestep.",
                    label="Maximum Timestep",
                    page="training",
                )
            )
        if t.num_timestep_buckets is not None and t.num_timestep_buckets < 2:
            errors.append(
                _make_issue(
                    "error",
                    "training.num_timestep_buckets",
                    "H3 timestep bucketing requires at least 2 buckets.",
                    label="Timestep Buckets",
                    page="training",
                )
            )
        unsupported_quantization = (
            ("int8_base", "int8 Base"),
            ("int8_base_dynamic", "int8 Base (dynamic)"),
            ("int8_convrot_dynamic", "INT8 ConvRot (dynamic)"),
            ("nf4_base", "NF4 Base"),
            ("fp8_w8a8", "FP8 W8A8"),
            ("int4_convrot_base", "INT4 ConvRot Base"),
            ("int4_convrot_dynamic", "INT4 ConvRot (dynamic)"),
            ("w4a4g4", "W4A4G4"),
            ("w4a8", "W4A8"),
            ("w4a4g8", "W4A4G8"),
        )
        for field, label in unsupported_quantization:
            if getattr(t, field, False):
                errors.append(
                    _make_issue(
                        "error",
                        f"training.{field}",
                        f"MiniMax H3 training does not support {label}.",
                        label=label,
                        page="training",
                    )
                )
        has_sample_prompts = _has_text(t.sample_prompts) or _has_text(t.sample_prompts_text)
        sampling_scheduled = bool(t.sample_at_first or t.sample_every_n_steps or t.sample_every_n_epochs)
        if has_sample_prompts and effective_training.h3_training_mode != "fl2va":
            errors.append(
                _make_issue(
                    "error",
                    "training.sample_prompts",
                    "MiniMax H3 training-time sampling currently supports only FL2VA; use the Inference page for Ref2VA samples.",
                    label="Sample Prompts",
                    page="training",
                )
            )
        if sampling_scheduled and not has_sample_prompts:
            errors.append(
                _make_issue(
                    "error",
                    "training.sample_prompts",
                    "MiniMax H3 training-time sampling requires a prompt file or prompts from the Samples page.",
                    label="Sample Prompts",
                    page="training",
                )
            )
        if has_sample_prompts:
            for field, label in (
                ("h3_text_encoder", "H3 Text Encoder"),
                ("h3_video_vae", "H3 Video VAE"),
                ("h3_audio_vae", "H3 Audio VAE"),
            ):
                if not _has_text(getattr(config.caching, field)):
                    errors.append(
                        _make_issue(
                            "error",
                            f"caching.{field}",
                            f"{label} is required for MiniMax H3 training-time sampling.",
                            label=label,
                            page="caching",
                        )
                    )
        if gui_dataset_active and not config.dataset.datasets:
            errors.append(
                _make_issue(
                    "error",
                    "dataset.datasets",
                    "Add at least one H3 training dataset or supply an external dataset or trainer TOML.",
                    label="Training Datasets",
                    page="dataset",
                )
            )
        for index, entry in enumerate(config.dataset.datasets if gui_dataset_active else ()):
            _validate_h3_dataset_entry(entry, index, errors=errors, warnings=warnings, one_frame=effective_training.one_frame)
            target_mode = "video" if entry.type == "image" else "audio" if entry.type == "audio" else entry.h3_target_modalities
            has_active_loss = (target_mode in {"av", "video"} and t.h3_video_loss_weight > 0) or (
                target_mode in {"av", "audio"} and t.h3_audio_loss_weight > 0
            )
            if not has_active_loss:
                errors.append(
                    _make_issue(
                        "error",
                        f"dataset.datasets.{index}.h3_target_modalities",
                        f"Dataset {index + 1} targets {target_mode}, but its configured H3 modality loss weight is zero.",
                        label=f"Dataset {index + 1} Target Mode",
                        page="dataset",
                    )
                )
        for index, entry in enumerate(config.dataset.validation_datasets):
            _validate_h3_dataset_entry(
                entry,
                index,
                errors=errors,
                warnings=warnings,
                collection="validation_datasets",
                one_frame=effective_training.one_frame,
            )
        validation_requested = bool(t.validate_at_start or t.validate_every_n_steps or t.validate_every_n_epochs)
        has_validation_config = bool(_has_text(t.validation_dataset_config) or config.dataset.validation_datasets)
        if validation_requested and not has_validation_config:
            errors.append(
                _make_issue(
                    "error",
                    "dataset.validation_datasets",
                    "H3 validation requires a validation dataset row or an external validation dataset config.",
                    label="Validation Datasets",
                    page="dataset",
                )
            )
        if _has_text(t.validation_dataset_config) and not validation_requested:
            errors.append(
                _make_issue(
                    "error",
                    "training.validation_dataset_config",
                    "H3 validation dataset config requires Validate at Start or a validation interval.",
                    label="Validation Dataset Config",
                    page="training",
                )
            )
        validation_options_changed = bool(
            t.validation_seed is not None
            or t.validation_timestep_bins != 4
            or t.validation_min_timestep != 0
            or t.validation_max_timestep != 1000
            or t.max_validation_items is not None
        )
        if validation_options_changed and not validation_requested:
            errors.append(
                _make_issue(
                    "error",
                    "training.validation_timestep_bins",
                    "H3 validation options require Validate at Start or a validation interval.",
                    label="Validation Options",
                    page="training",
                )
            )
        if t.validate_every_n_steps is not None and t.validate_every_n_steps < 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.validate_every_n_steps",
                    "Validate Every N Steps must be at least 1.",
                    label="Validation Step Interval",
                    page="training",
                )
            )
        if t.validate_every_n_epochs is not None and t.validate_every_n_epochs < 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.validate_every_n_epochs",
                    "Validate Every N Epochs must be at least 1.",
                    label="Validation Epoch Interval",
                    page="training",
                )
            )
        if t.validation_timestep_bins < 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.validation_timestep_bins",
                    "Validation timestep bins must be at least 1.",
                    label="Validation Timestep Bins",
                    page="training",
                )
            )
        if not 0 <= t.validation_min_timestep < t.validation_max_timestep <= 1000:
            errors.append(
                _make_issue(
                    "error",
                    "training.validation_min_timestep",
                    "Validation timestep range must satisfy 0 <= minimum < maximum <= 1000.",
                    label="Validation Timestep Range",
                    page="training",
                )
            )
        if t.max_validation_items is not None and t.max_validation_items < 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.max_validation_items",
                    "Maximum validation items must be at least 1.",
                    label="Maximum Validation Items",
                    page="training",
                )
            )
        return _build_report(errors, warnings)
    _validate_generated_av_metrics(t, page="training", errors=errors)
    if _has_text(getattr(t, "lr_group_scheduler_args", "")):
        try:
            parse_group_lr_scheduler_args(_split_cli_args(t.lr_group_scheduler_args))
        except (TypeError, ValueError, re.error) as exc:
            errors.append(
                _make_issue(
                    "error",
                    "training.lr_group_scheduler_args",
                    f"Per-group LR scheduler rules are invalid: {exc}",
                    label="Per-Group LR Schedulers",
                    page="training",
                )
            )
        optimizer_type = str(t.optimizer_type or "").lower()
        if optimizer_type.endswith("schedulefree") or optimizer_type in {"automagic", "automagic3", "automagicv3"}:
            errors.append(
                _make_issue(
                    "error",
                    "training.lr_group_scheduler_args",
                    "Per-group LR schedulers cannot be combined with a schedule-free optimizer.",
                    label="Per-Group LR Schedulers",
                    page="training",
                )
            )
        if bool(getattr(t, "ltx2_remote_stage", False)):
            errors.append(
                _make_issue(
                    "error",
                    "training.lr_group_scheduler_args",
                    "Per-group LR schedulers are not supported with remote-stage training.",
                    label="Per-Group LR Schedulers",
                    page="training",
                )
            )
    modality_control_names = [
        f"{modality}_{suffix}"
        for modality in ("video", "audio", "cross_modal")
        for suffix in ("rank_dropout", "module_dropout", "max_grad_norm", "weight_decay")
    ]
    active_modality_controls = [name for name in modality_control_names if getattr(t, name, None) is not None]
    for name in active_modality_controls:
        value = float(getattr(t, name))
        is_dropout = name.endswith(("rank_dropout", "module_dropout"))
        valid = math.isfinite(value) and (0.0 <= value < 1.0 if is_dropout else value >= 0.0)
        if not valid:
            expected = "finite and in [0, 1)" if is_dropout else "finite and non-negative"
            errors.append(
                _make_issue(
                    "error",
                    f"training.{name}",
                    f"{name.replace('_', ' ').title()} must be {expected}.",
                    label=name.replace("_", " ").title(),
                    page="training",
                )
            )
    if active_modality_controls and "lycoris" in str(getattr(t, "network_module", "") or "").lower():
        errors.append(
            _make_issue(
                "error",
                f"training.{active_modality_controls[0]}",
                "Per-modality dropout and optimizer controls require the built-in LTX LoRA network.",
                label="Per-Modality Optimization",
                page="training",
            )
        )
    active_modality_clip = [name for name in active_modality_controls if name.endswith("max_grad_norm")]
    if active_modality_clip and bool(getattr(t, "ltx2_model_parallel", False)):
        errors.append(
            _make_issue(
                "error",
                f"training.{active_modality_clip[0]}",
                "Per-modality gradient clipping is not supported with model parallel training.",
                label="Per-Modality Gradient Clipping",
                page="training",
            )
        )
    active_modality_optimizer = [name for name in active_modality_controls if name.endswith(("max_grad_norm", "weight_decay"))]
    if active_modality_optimizer and bool(getattr(t, "ltx2_remote_stage", False)):
        errors.append(
            _make_issue(
                "error",
                f"training.{active_modality_optimizer[0]}",
                "Per-modality clipping and weight decay are not supported with remote-stage training.",
                label="Per-Modality Optimizer Controls",
                page="training",
            )
        )
    effective_gemma_safetensors = _effective_gemma_safetensors(t.gemma_safetensors, config.default_gemma_safetensors, t.gemma_root)

    if not _has_training_checkpoint(config):
        errors.append(
            _make_issue(
                "error",
                "training.ltx2_checkpoint",
                "LTX-2 Checkpoint is required.",
                label="LTX-2 Checkpoint",
                page="training",
            )
        )

    if t.log_with == "tensorboard" and not _has_text(t.logging_dir):
        errors.append(
            _make_issue(
                "error",
                "training.logging_dir",
                "Log Dir is required when Logger is set to TensorBoard.",
                label="Log Dir",
                page="training",
            )
        )

    _validate_gemma_quantization_combo(
        errors=errors,
        gemma_load_in_8bit=t.gemma_load_in_8bit,
        gemma_load_in_4bit=t.gemma_load_in_4bit,
        gemma_safetensors=effective_gemma_safetensors,
        field_prefix="training",
        page="training",
    )

    if t.full_fp16 and t.full_bf16:
        message = "Full FP16 and Full BF16 cannot be enabled together."
        errors.append(_make_issue("error", "training.full_fp16", message, label="Full FP16", page="training"))
        errors.append(_make_issue("error", "training.full_bf16", message, label="Full BF16", page="training"))

    if t.fp8_w8a8 and not t.fp8_scaled:
        message = "W8A8 requires FP8 Scaled."
        errors.append(_make_issue("error", "training.fp8_w8a8", message, label="W8A8", page="training"))
        errors.append(_make_issue("error", "training.fp8_scaled", message, label="FP8 Scaled", page="training"))
    if t.fp8_w8a8 and not t.fp8_base:
        message = "W8A8 requires FP8 Base."
        errors.append(_make_issue("error", "training.fp8_w8a8", message, label="W8A8", page="training"))
        errors.append(_make_issue("error", "training.fp8_base", message, label="FP8 Base", page="training"))

    if t.loftq_init and not t.nf4_base:
        message = "LoftQ Init requires NF4 Base."
        errors.append(_make_issue("error", "training.loftq_init", message, label="LoftQ Init", page="training"))
        errors.append(_make_issue("error", "training.nf4_base", message, label="NF4 Base", page="training"))

    _quantized_base_modes = [
        ("training.int8_base", getattr(t, "int8_base", False), "int8 Base"),
        ("training.int8_base_dynamic", getattr(t, "int8_base_dynamic", False), "int8 Base (dynamic)"),
        ("training.int8_convrot_base", getattr(t, "int8_convrot_base", False), "Pruned INT8 ConvRot Base"),
        ("training.int8_convrot_dynamic", getattr(t, "int8_convrot_dynamic", False), "INT8 ConvRot (dynamic)"),
        ("training.w4a4g4", getattr(t, "w4a4g4", False), "W4A4G4"),
        ("training.w4a8", getattr(t, "w4a8", False), "W4A8"),
        ("training.w4a4g8", getattr(t, "w4a4g8", False), "W4A4G8"),
    ]
    _enabled_quantized_base_modes = [mode for mode in _quantized_base_modes if mode[1]]
    if len(_enabled_quantized_base_modes) > 1:
        message = "Only one quantized base mode can be enabled."
        for field, _enabled, label in _enabled_quantized_base_modes:
            errors.append(_make_issue("error", field, message, label=label, page="training"))
    if len(_enabled_quantized_base_modes) == 1:
        _quantized_field, _enabled, _quantized_label = _enabled_quantized_base_modes[0]
        for _conf_field, _conf_val, _conf_label in (
            ("training.fp8_base", t.fp8_base, "FP8 Base"),
            ("training.fp8_scaled", t.fp8_scaled, "FP8 Scaled"),
            ("training.nf4_base", t.nf4_base, "NF4 Base"),
        ):
            if _conf_val:
                message = f"{_quantized_label} is mutually exclusive with {_conf_label}."
                errors.append(_make_issue("error", _quantized_field, message, label=_quantized_label, page="training"))
                errors.append(_make_issue("error", _conf_field, message, label=_conf_label, page="training"))
    _int4_scale_refine_steps = int(getattr(t, "int4_convrot_scale_refine_steps", 0) or 0)
    if _int4_scale_refine_steps < 0:
        errors.append(
            _make_issue(
                "error",
                "training.int4_convrot_scale_refine_steps",
                "INT4 scale refinement steps must be zero or greater.",
                label="INT4 Scale Refine Steps",
                page="training",
            )
        )
    elif _int4_scale_refine_steps and not (getattr(t, "w4a4g4", False) or getattr(t, "w4a8", False) or getattr(t, "w4a4g8", False)):
        errors.append(
            _make_issue(
                "error",
                "training.int4_convrot_scale_refine_steps",
                "INT4 scale refinement requires a dynamic W4A4G4, W4A8, or W4A4G8 base mode.",
                label="INT4 Scale Refine Steps",
                page="training",
            )
        )
    _int4_group_scales = int(getattr(t, "int4_convrot_group_scales", 0) or 0)
    if _int4_group_scales < 0 or (
        _int4_group_scales and (_int4_group_scales < 16 or _int4_group_scales & (_int4_group_scales - 1))
    ):
        errors.append(
            _make_issue(
                "error",
                "training.int4_convrot_group_scales",
                "INT4 group scales must be 0/off or a power of two of at least 16.",
                label="INT4 Group Scales",
                page="training",
            )
        )
    elif _int4_group_scales and not (getattr(t, "w4a4g4", False) or getattr(t, "w4a8", False) or getattr(t, "w4a4g8", False)):
        errors.append(
            _make_issue(
                "error",
                "training.int4_convrot_group_scales",
                "INT4 group scales require a dynamic W4A4G4, W4A8, or W4A4G8 base mode.",
                label="INT4 Group Scales",
                page="training",
            )
        )
    if getattr(t, "int4_convrot_group_ratio_q8", False) and not _int4_group_scales:
        errors.append(
            _make_issue(
                "error",
                "training.int4_convrot_group_ratio_q8",
                "INT4 Q8.8 group-ratio storage requires INT4 group scales.",
                label="INT4 Q8.8 Group Ratios",
                page="training",
            )
        )
    _int4_compare_raw = str(getattr(t, "int4_convrot_compare_group_scales", "") or "").strip()
    if _int4_compare_raw:
        try:
            _int4_compare_values = [int(part.strip()) for part in _int4_compare_raw.replace(";", ",").split(",") if part.strip()]
        except ValueError:
            _int4_compare_values = []
        _int4_compare_invalid = not _int4_compare_values or any(
            value < 0 or (value and (value < 16 or value & (value - 1))) for value in _int4_compare_values
        )
        if _int4_compare_invalid:
            errors.append(
                _make_issue(
                    "error",
                    "training.int4_convrot_compare_group_scales",
                    "INT4 comparison sizes must be a comma-separated list of 0 or powers of two of at least 16.",
                    label="INT4 Group-Scale Comparison",
                    page="training",
                )
            )
        if not (getattr(t, "w4a4g4", False) or getattr(t, "w4a8", False) or getattr(t, "w4a4g8", False)):
            errors.append(
                _make_issue(
                    "error",
                    "training.int4_convrot_compare_group_scales",
                    "INT4 group-scale comparison requires a dynamic W4A4G4, W4A8, or W4A4G8 base mode.",
                    label="INT4 Group-Scale Comparison",
                    page="training",
                )
            )
        if not getattr(t, "int4_convrot_quality_report", ""):
            errors.append(
                _make_issue(
                    "error",
                    "training.int4_convrot_compare_group_scales",
                    "INT4 group-scale comparison requires an INT4 quality report path.",
                    label="INT4 Group-Scale Comparison",
                    page="training",
                )
            )
    if getattr(t, "convrot_policy", "") and not (
        getattr(t, "int8_convrot_base", False)
        or getattr(t, "int8_convrot_dynamic", False)
        or getattr(t, "w4a4g4", False)
        or getattr(t, "w4a8", False)
        or getattr(t, "w4a4g8", False)
    ):
        errors.append(
            _make_issue(
                "error",
                "training.convrot_policy",
                "ConvRot Policy requires an INT8 or INT4 ConvRot base mode.",
                label="ConvRot Policy",
                page="training",
            )
        )

    network_module = t.network_module or get_ltx2_training_network_module_default()
    lycoris_requested = (
        "lycoris" in network_module.lower()
        or bool(getattr(t, "lycoris_config", ""))
        or bool(getattr(t, "lycoris_algo", ""))
        or getattr(t, "lycoris_factor", None) is not None
        or getattr(t, "lycoris_conv_dim", None) is not None
        or getattr(t, "lycoris_conv_alpha", None) is not None
        or getattr(t, "lycoris_dropout", None) is not None
        or str(getattr(t, "lora_target_preset", "") or "").lower() == "lycoris"
    )

    if t.use_dora:
        if network_module in {"networks.loha", "lycoris.kohya"} or lycoris_requested:
            errors.append(
                _make_issue(
                    "error",
                    "training.use_dora",
                    "DoRA/DokR is currently available only with the native LoRA or native LoKr backend.",
                    label="DoRA/DokR",
                    page="training",
                )
            )

    if t.use_dora_oft:
        if network_module in {"networks.loha", "lycoris.kohya"} or lycoris_requested:
            errors.append(
                _make_issue(
                    "error",
                    "training.use_dora_oft",
                    "DoRA-OFT/DoKr-OFT is currently available only with the native LoRA or native LoKr backend.",
                    label="DoRA-OFT/DoKr-OFT",
                    page="training",
                )
            )
        if t.use_dora:
            message = "DoRA/DokR and DoRA-OFT/DoKr-OFT cannot be enabled together."
            errors.append(_make_issue("error", "training.use_dora", message, label="DoRA/DokR", page="training"))
            errors.append(_make_issue("error", "training.use_dora_oft", message, label="DoRA-OFT/DoKr-OFT", page="training"))
        if t.adaptive_rank:
            message = "Adaptive rank is not supported with DoRA-OFT/DoKr-OFT."
            errors.append(_make_issue("error", "training.use_dora_oft", message, label="DoRA-OFT/DoKr-OFT", page="training"))
            errors.append(_make_issue("error", "training.adaptive_rank", message, label="Adaptive Rank", page="training"))

    if getattr(t, "use_oft", False):
        # Plain OFT is honored only by the native LoRA backend. The LoKr backend
        # ignores use_oft and exposes OFT only through DoKr-OFT (use_dora_oft).
        if lycoris_requested or network_module not in {
            "networks.lora",
            "networks.lora_ltx2",
            "musubi_tuner.networks.lora",
            "musubi_tuner.networks.lora_ltx2",
        }:
            errors.append(
                _make_issue(
                    "error",
                    "training.use_oft",
                    "OFT is currently available only with the native LoRA backend. Use DoRA-OFT/DoKr-OFT for the LoKr backend.",
                    label="OFT",
                    page="training",
                )
            )
        if t.use_dora_oft:
            message = "OFT and DoRA-OFT/DoKr-OFT cannot be enabled together."
            errors.append(_make_issue("error", "training.use_oft", message, label="OFT", page="training"))
            errors.append(_make_issue("error", "training.use_dora_oft", message, label="DoRA-OFT/DoKr-OFT", page="training"))
        if t.use_dora:
            message = "OFT and DoRA/DokR cannot be enabled together."
            errors.append(_make_issue("error", "training.use_oft", message, label="OFT", page="training"))
            errors.append(_make_issue("error", "training.use_dora", message, label="DoRA/DokR", page="training"))

    if getattr(t, "use_rslora", False):
        if t.use_dora_oft:
            message = "rsLoRA is not supported with DoRA-OFT/DoKr-OFT."
            errors.append(_make_issue("error", "training.use_rslora", message, label="rsLoRA", page="training"))
            errors.append(_make_issue("error", "training.use_dora_oft", message, label="DoRA-OFT/DoKr-OFT", page="training"))
        if getattr(t, "use_oft", False):
            message = "rsLoRA is not supported with OFT."
            errors.append(_make_issue("error", "training.use_rslora", message, label="rsLoRA", page="training"))
            errors.append(_make_issue("error", "training.use_oft", message, label="OFT", page="training"))
        if lycoris_requested or network_module not in {
            "networks.lora",
            "networks.lora_ltx2",
            "musubi_tuner.networks.lora",
            "musubi_tuner.networks.lora_ltx2",
        }:
            errors.append(
                _make_issue(
                    "error",
                    "training.use_rslora",
                    "rsLoRA is currently available only with the native LoRA backend.",
                    label="rsLoRA",
                    page="training",
                )
            )

    if getattr(t, "lycoris_factor", None) is not None and t.lycoris_factor <= 0:
        errors.append(
            _make_issue(
                "error",
                "training.lycoris_factor",
                "LyCORIS factor must be greater than 0.",
                label="LyCORIS Factor",
                page="training",
            )
        )
    if getattr(t, "lycoris_conv_dim", None) is not None and t.lycoris_conv_dim <= 0:
        errors.append(
            _make_issue(
                "error",
                "training.lycoris_conv_dim",
                "LyCORIS conv dim must be greater than 0.",
                label="LyCORIS Conv Dim",
                page="training",
            )
        )
    if getattr(t, "lycoris_conv_alpha", None) is not None and t.lycoris_conv_alpha < 0:
        errors.append(
            _make_issue(
                "error",
                "training.lycoris_conv_alpha",
                "LyCORIS conv alpha cannot be negative.",
                label="LyCORIS Conv Alpha",
                page="training",
            )
        )
    if getattr(t, "lycoris_dropout", None) is not None and not (0 <= t.lycoris_dropout <= 1):
        errors.append(
            _make_issue(
                "error",
                "training.lycoris_dropout",
                "LyCORIS dropout must be between 0 and 1.",
                label="LyCORIS Dropout",
                page="training",
            )
        )

    if t.blockwise_checkpointing:
        warnings.append(
            _make_issue(
                "warning",
                "training.blockwise_checkpointing",
                "Blockwise checkpointing checkpoints blocks individually and reloads state during backward. On the 832x480x49 video dataset, peak VRAM is typically 4-6 GiB with --blocks_to_swap 47.",
                label="Blockwise Checkpointing",
                page="training",
            )
        )

    if t.block_swap_h2d_only:
        if t.blocks_to_swap in (None, 0):
            errors.append(
                _make_issue(
                    "error",
                    "training.block_swap_h2d_only",
                    "H2D-only block swap requires Blocks To Swap to be greater than 0.",
                    label="H2D-only Block Swap",
                    page="training",
                )
            )
        if not (t.gradient_checkpointing or t.blockwise_checkpointing):
            errors.append(
                _make_issue(
                    "error",
                    "training.block_swap_h2d_only",
                    "H2D-only block swap requires gradient checkpointing for training.",
                    label="H2D-only Block Swap",
                    page="training",
                )
            )
        if t.block_swap_ring_size < 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.block_swap_ring_size",
                    "Block swap ring size must be at least 1.",
                    label="Block Swap Ring Size",
                    page="training",
                )
            )

    if getattr(t, "ltx2_compile_inner_blocks", False):
        if not t.compile:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_compile_inner_blocks",
                    "Compile inner LTX blocks requires torch.compile.",
                    label="Compile Inner LTX Blocks",
                    page="training",
                )
            )
        if t.blocks_to_swap not in (None, 0) or t.blockwise_checkpointing or t.gradient_checkpointing_cpu_offload:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_compile_inner_blocks",
                    "Compile inner LTX blocks requires resident weights and activations.",
                    label="Compile Inner LTX Blocks",
                    page="training",
                )
            )

    if getattr(t, "ltx2_bounded_activation_offload", False):
        conflicts = []
        if not t.gradient_checkpointing:
            conflicts.append("Gradient Checkpointing must be enabled")
        if t.gradient_checkpointing_cpu_offload:
            conflicts.append("Checkpoint CPU Offload")
        if t.blockwise_checkpointing:
            conflicts.append("Blockwise Checkpointing")
        if t.ltx2_partial_gradient_checkpointing:
            conflicts.append("Partial Gradient Checkpointing")
        if t.compile:
            conflicts.append("torch.compile")
        if t.ltx2_model_parallel:
            conflicts.append("Model Parallel")
        if t.ltx2_remote_stage:
            conflicts.append("Remote Stage")
        if conflicts:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_bounded_activation_offload",
                    "Bounded Activation Offload configuration conflict: " + ", ".join(conflicts) + ".",
                    label="Bounded Activation Offload",
                    page="training",
                )
            )
        max_inflight = t.ltx2_activation_offload_max_inflight
        keep_trailing = t.ltx2_activation_offload_keep_trailing
        min_mb = t.ltx2_activation_offload_min_mb
        if max_inflight is not None and max_inflight < 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_activation_offload_max_inflight",
                    "Activation offload maximum in-flight calls must be at least 1.",
                    label="Activation Offload In-Flight Limit",
                    page="training",
                )
            )
        if keep_trailing is not None and keep_trailing < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_activation_offload_keep_trailing",
                    "Activation offload trailing block count cannot be negative.",
                    label="Activation Offload Trailing Blocks",
                    page="training",
                )
            )
        if min_mb is not None and min_mb < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_activation_offload_min_mb",
                    "Activation offload minimum size cannot be negative.",
                    label="Activation Offload Minimum Size",
                    page="training",
                )
            )

    try:
        video_anchor_strength = float(t.video_anchor_strength)
    except (TypeError, ValueError):
        video_anchor_strength = float("nan")
    if not math.isfinite(video_anchor_strength) or not 0.0 <= video_anchor_strength <= 1.0:
        errors.append(
            _make_issue(
                "error",
                "training.video_anchor_strength",
                "Video Anchor Strength must be a finite number in the inclusive range 0.0 to 1.0.",
                label="Video Anchor Strength",
                page="conditioning",
            )
        )
    elif video_anchor_strength != 1.0 and not t.ltx2_graded_conditioning:
        errors.append(
            _make_issue(
                "error",
                "training.ltx2_graded_conditioning",
                "Enable Graded Conditioning to use Video Anchor Strength below 1.0.",
                label="Graded Conditioning",
                page="conditioning",
            )
        )

    if t.ltx2_causal_temporal_attention:
        if t.ltx2_mode == "audio" or t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_causal_temporal_attention",
                    "Causal Temporal Attention requires a video training path.",
                    label="Causal Temporal Attention",
                    page="conditioning",
                )
            )
        if not t.sdpa:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_causal_temporal_attention",
                    "Causal Temporal Attention requires SDPA.",
                    label="Causal Temporal Attention",
                    page="conditioning",
                )
            )

    try:
        soft_av_sigma = float(t.ltx2_soft_av_alignment_sigma)
    except (TypeError, ValueError):
        soft_av_sigma = float("nan")
    if not math.isfinite(soft_av_sigma) or soft_av_sigma <= 0.0:
        errors.append(
            _make_issue(
                "error",
                "training.ltx2_soft_av_alignment_sigma",
                "Soft AV Alignment Sigma must be finite and greater than zero.",
                label="Soft AV Alignment Sigma",
                page="conditioning",
            )
        )
    if t.ltx2_soft_av_alignment:
        if t.ltx2_mode != "av" or t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_soft_av_alignment",
                    "Soft AV Alignment requires AV mode.",
                    label="Soft AV Alignment",
                    page="conditioning",
                )
            )
        if not t.sdpa:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_soft_av_alignment",
                    "Soft AV Alignment requires SDPA.",
                    label="Soft AV Alignment",
                    page="conditioning",
                )
            )

    if t.ltx2_model_parallel:
        if t.ltx2_remote_stage:
            message = "LTX2 Model Parallel and LTX2 Remote Stage cannot be enabled together."
            errors.append(_make_issue("error", "training.ltx2_model_parallel", message, label="Model Parallel", page="training"))
            errors.append(_make_issue("error", "training.ltx2_remote_stage", message, label="Remote Stage", page="training"))

        if t.blocks_to_swap not in (None, 0):
            errors.append(
                _make_issue(
                    "error",
                    "training.blocks_to_swap",
                    "LTX2 Model Parallel is incompatible with block swapping.",
                    label="Blocks To Swap",
                    page="training",
                )
            )
        if t.blockwise_checkpointing:
            errors.append(
                _make_issue(
                    "error",
                    "training.blockwise_checkpointing",
                    "LTX2 Model Parallel is not compatible with blockwise checkpointing yet.",
                    label="Blockwise Checkpointing",
                    page="training",
                )
            )
        if t.compile:
            errors.append(
                _make_issue(
                    "error",
                    "training.compile",
                    "LTX2 Model Parallel is not compatible with torch.compile yet.",
                    label="Compile",
                    page="training",
                )
            )

        accelerate_args = _split_cli_args(t.accelerate_extra_args)
        if "--multi_gpu" in accelerate_args:
            errors.append(
                _make_issue(
                    "error",
                    "training.accelerate_extra_args",
                    "LTX2 Model Parallel is single-process; remove --multi_gpu from Accelerate Extra Args.",
                    label="Accelerate Extra Args",
                    page="training",
                )
            )
        num_processes = _accelerate_num_processes(t.accelerate_extra_args)
        if num_processes is not None and num_processes != 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.accelerate_extra_args",
                    "LTX2 Model Parallel requires Accelerate --num_processes 1.",
                    label="Accelerate Extra Args",
                    page="training",
                )
            )
        elif num_processes is None:
            warnings.append(
                _make_issue(
                    "warning",
                    "training.accelerate_extra_args",
                    "LTX2 Model Parallel should be launched with --num_processes 1.",
                    label="Accelerate Extra Args",
                    page="training",
                )
            )

        device_ids = _parse_csv_ints(t.ltx2_model_parallel_devices)
        if device_ids is None:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_model_parallel_devices",
                    "Model Parallel Devices must be a comma-separated integer list.",
                    label="Model Parallel Devices",
                    page="training",
                )
            )
        elif device_ids:
            if len(device_ids) < 2:
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_model_parallel_devices",
                        "LTX2 Model Parallel requires at least two CUDA devices.",
                        label="Model Parallel Devices",
                        page="training",
                    )
                )
            if len(set(device_ids)) != len(device_ids):
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_model_parallel_devices",
                        "Model Parallel Devices must be unique.",
                        label="Model Parallel Devices",
                        page="training",
                    )
                )
            if device_ids[0] != 0:
                warnings.append(
                    _make_issue(
                        "warning",
                        "training.ltx2_model_parallel_devices",
                        "The first model-parallel device should usually be 0 after CUDA_VISIBLE_DEVICES remapping.",
                        label="Model Parallel Devices",
                        page="training",
                    )
                )

        split_points = _parse_csv_ints(t.ltx2_model_parallel_splits)
        if split_points is None:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_model_parallel_splits",
                    "Model Parallel Splits must be a comma-separated integer list.",
                    label="Model Parallel Splits",
                    page="training",
                )
            )
        elif split_points:
            if split_points != sorted(split_points) or len(set(split_points)) != len(split_points):
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_model_parallel_splits",
                        "Model Parallel Splits must be strictly increasing.",
                        label="Model Parallel Splits",
                        page="training",
                    )
                )
            if split_points[0] <= 0 or split_points[-1] >= 48:
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_model_parallel_splits",
                        "Model Parallel Splits must be inside the LTX2 transformer block range 1..47.",
                        label="Model Parallel Splits",
                        page="training",
                    )
                )
            if device_ids and len(split_points) != len(device_ids) - 1:
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_model_parallel_splits",
                        "Model Parallel Splits must contain one fewer value than Model Parallel Devices.",
                        label="Model Parallel Splits",
                        page="training",
                    )
                )

        if t.ltx2_mp_profile_log_every <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_mp_profile_log_every",
                    "Model-parallel profile log interval must be greater than 0.",
                    label="MP Profile Log Every",
                    page="training",
                )
            )
        if t.ltx2_mp_int8_block_size <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_mp_int8_block_size",
                    "Model-parallel codec block size must be greater than 0.",
                    label="MP Codec Block Size",
                    page="training",
                )
            )

    if t.ltx2_remote_stage:
        if t.blocks_to_swap not in (None, 0):
            errors.append(
                _make_issue(
                    "error",
                    "training.blocks_to_swap",
                    "LTX2 Remote Stage is incompatible with block swapping.",
                    label="Blocks To Swap",
                    page="training",
                )
            )
        if t.blockwise_checkpointing:
            errors.append(
                _make_issue(
                    "error",
                    "training.blockwise_checkpointing",
                    "LTX2 Remote Stage is not compatible with blockwise checkpointing yet.",
                    label="Blockwise Checkpointing",
                    page="training",
                )
            )
        if t.compile:
            errors.append(
                _make_issue(
                    "error",
                    "training.compile",
                    "LTX2 Remote Stage is not compatible with torch.compile yet.",
                    label="Compile",
                    page="training",
                )
            )

        accelerate_args = _split_cli_args(t.accelerate_extra_args)
        if "--multi_gpu" in accelerate_args:
            errors.append(
                _make_issue(
                    "error",
                    "training.accelerate_extra_args",
                    "LTX2 Remote Stage is single-process; remove --multi_gpu from Accelerate Extra Args.",
                    label="Accelerate Extra Args",
                    page="training",
                )
            )
        num_processes = _accelerate_num_processes(t.accelerate_extra_args)
        if num_processes is not None and num_processes != 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.accelerate_extra_args",
                    "LTX2 Remote Stage requires Accelerate --num_processes 1.",
                    label="Accelerate Extra Args",
                    page="training",
                )
            )
        elif num_processes is None:
            warnings.append(
                _make_issue(
                    "warning",
                    "training.accelerate_extra_args",
                    "LTX2 Remote Stage should be launched with --num_processes 1.",
                    label="Accelerate Extra Args",
                    page="training",
                )
            )

        specs, specs_error = _parse_remote_stage_specs(t.ltx2_remote_stage_specs)
        if specs_error:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_specs",
                    specs_error,
                    label="Remote Stage Specs",
                    page="training",
                )
            )
        elif specs:
            first_start = specs[0][2]
            last_end = specs[-1][3]
            if first_start < 0 or last_end > 48:
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_remote_stage_specs",
                        "Remote Stage Specs block ranges must stay inside 0..48 for LTX-2.",
                        label="Remote Stage Specs",
                        page="training",
                    )
                )
            if last_end != 48:
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_remote_stage_specs",
                        "Remote Stage Specs must currently cover the suffix through block 48.",
                        label="Remote Stage Specs",
                        page="training",
                    )
                )
        else:
            if not _has_text(t.ltx2_remote_stage_host):
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_remote_stage_host",
                        "Remote Stage Host is required when specs are empty.",
                        label="Remote Stage Host",
                        page="training",
                    )
                )
            if not (0 < int(t.ltx2_remote_stage_port) < 65536):
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_remote_stage_port",
                        "Remote Stage Port must be in 1..65535.",
                        label="Remote Stage Port",
                        page="training",
                    )
                )
            if t.ltx2_remote_stage_split < 0 or t.ltx2_remote_stage_split >= 48:
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_remote_stage_split",
                        "Remote Stage Split must be a block index in 0..47.",
                        label="Remote Stage Split",
                        page="training",
                    )
                )

        if t.ltx2_remote_stage_timeout <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_timeout",
                    "Remote Stage Timeout must be greater than 0.",
                    label="Remote Stage Timeout",
                    page="training",
                )
            )
        if t.ltx2_remote_stage_int8_block_size <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_int8_block_size",
                    "Remote Stage codec block size must be greater than 0.",
                    label="Remote Stage Codec Block Size",
                    page="training",
                )
            )
        if t.ltx2_remote_stage_metadata_cache_size <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_metadata_cache_size",
                    "Remote Stage Metadata Cache Size must be greater than 0.",
                    label="Remote Metadata Cache Size",
                    page="training",
                )
            )
        if t.ltx2_remote_stage_aq_cache_size < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_aq_cache_size",
                    "Remote Stage AQ Cache Size must be >= 0.",
                    label="Remote AQ Cache Size",
                    page="training",
                )
            )
        if t.ltx2_remote_stage_trainable_scope != "auto" and not t.ltx2_remote_stage_trainable:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_trainable_scope",
                    "Remote Stage Trainable Scope requires Remote Stage Trainable.",
                    label="Remote Trainable Scope",
                    page="training",
                )
            )

    if t.awq_calibration and not t.nf4_base:
        message = "AWQ Calibration requires NF4 Base."
        errors.append(_make_issue("error", "training.awq_calibration", message, label="AWQ Calibration", page="training"))
        errors.append(_make_issue("error", "training.nf4_base", message, label="NF4 Base", page="training"))

    if t.av_cross_grad_surgery:
        if t.ltx2_mode != "av":
            errors.append(
                _make_issue(
                    "error",
                    "training.av_cross_grad_surgery",
                    "AV Cross Grad Surgery requires LTX2 Mode = av.",
                    label="AV Cross Grad Surgery",
                    page="training",
                )
            )
        if t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_cross_grad_surgery",
                    "AV Cross Grad Surgery requires a video+audio transformer, not Audio-only Model.",
                    label="AV Cross Grad Surgery",
                    page="training",
                )
            )
        if t.ltx2_remote_stage:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_cross_grad_surgery",
                    "AV Cross Grad Surgery is not supported with Remote Stage.",
                    label="AV Cross Grad Surgery",
                    page="training",
                )
            )
        try:
            parse_av_cross_grad_surgery_args(_split_cli_args(t.av_cross_grad_surgery_args), total_layers=48)
        except (TypeError, ValueError) as exc:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_cross_grad_surgery_args",
                    f"AV Cross Grad Surgery Args are invalid: {exc}",
                    label="AV Cross Grad Surgery Args",
                    page="training",
                )
            )

    if t.av_attention_loss_weighting:
        if t.ltx2_mode != "av":
            errors.append(
                _make_issue(
                    "error",
                    "training.av_attention_loss_weighting",
                    "AV Attention Loss Weighting requires LTX2 Mode = av.",
                    label="AV Attention Loss Weighting",
                    page="training",
                )
            )
        if t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_attention_loss_weighting",
                    "AV Attention Loss Weighting requires a video+audio transformer, not Audio-only Model.",
                    label="AV Attention Loss Weighting",
                    page="training",
                )
            )
        if t.av_attention_loss_max < 1.0:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_attention_loss_max",
                    "AV Attention Loss Max must be >= 1.0.",
                    label="AV Attention Loss Max",
                    page="training",
                )
            )
        if t.av_attention_loss_warmup_steps < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_attention_loss_warmup_steps",
                    "AV Attention Loss Warmup Steps must be >= 0.",
                    label="AV Attention Loss Warmup",
                    page="training",
                )
            )

    if t.av_curriculum_mode != "none":
        if t.ltx2_mode != "av" or t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_curriculum_mode",
                    "AV Curriculum requires LTX2 Mode = av and a joint video+audio transformer.",
                    label="AV Curriculum",
                    page="techniques",
                )
            )
        if t.av_curriculum_interval_steps <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_curriculum_interval_steps",
                    "AV Curriculum Interval Steps must be greater than 0.",
                    label="AV Curriculum Interval",
                    page="techniques",
                )
            )
        if t.av_curriculum_mode == "two_stage":
            if t.av_curriculum_stage1_steps <= 0:
                errors.append(
                    _make_issue(
                        "error",
                        "training.av_curriculum_stage1_steps",
                        "Two-stage AV Curriculum requires Stage 1 Steps greater than 0.",
                        label="AV Curriculum Stage 1 Steps",
                        page="techniques",
                    )
                )
            if t.av_curriculum_stage1_policy == t.av_curriculum_stage2_policy:
                errors.append(
                    _make_issue(
                        "error",
                        "training.av_curriculum_stage2_policy",
                        "Two-stage AV Curriculum requires different stage policies.",
                        label="AV Curriculum Stage 2 Policy",
                        page="techniques",
                    )
                )
            covered_policies = {t.av_curriculum_stage1_policy, t.av_curriculum_stage2_policy}
            if not (
                ("video" in covered_policies or "joint" in covered_policies)
                and ("audio" in covered_policies or "joint" in covered_policies)
            ):
                errors.append(
                    _make_issue(
                        "error",
                        "training.av_curriculum_stage2_policy",
                        "Two-stage AV Curriculum policies must collectively train video and audio.",
                        label="AV Curriculum Stage 2 Policy",
                        page="techniques",
                    )
                )
        conflicts = []
        inferred_ic_strategy = t.ic_lora_strategy
        if inferred_ic_strategy == "auto" and t.lora_target_preset in {
            "v2v",
            "audio_ref_ic",
            "av_ic",
            "video_ref_only_av",
        }:
            inferred_ic_strategy = t.lora_target_preset
        if inferred_ic_strategy not in {"auto", "none"}:
            conflicts.append("IC-LoRA")
        if t.ltx2_train_direction != "joint":
            conflicts.append("Directional Training")
        if t.audio_loss_balance_mode != "none":
            conflicts.append("Audio Loss Balance")
        if t.modality_freeze_check_interval > 0:
            conflicts.append("Modality Freeze")
        if t.audio_silence_regularizer:
            conflicts.append("Audio Silence Regularizer")
        if t.self_flow:
            conflicts.append("Self-Flow")
        if t.crepa:
            conflicts.append("CREPA")
        if t.cts_lambda_video_driven > 0 or t.cts_lambda_audio_driven > 0:
            conflicts.append("Cross-Task Synergy")
        if conflicts:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_curriculum_mode",
                    f"AV Curriculum cannot be combined with: {', '.join(conflicts)}.",
                    label="AV Curriculum",
                    page="techniques",
                )
            )
        if t.video_loss_weight <= 0 or t.audio_loss_weight <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_curriculum_mode",
                    "AV Curriculum requires positive Video Loss Weight and Audio Loss Weight.",
                    label="AV Curriculum",
                    page="techniques",
                )
            )

    if t.differential_guidance:
        try:
            from musubi_tuner.differential_guidance import DifferentialGuidanceConfig

            DifferentialGuidanceConfig.from_args(t)
        except (TypeError, ValueError) as exc:
            errors.append(
                _make_issue(
                    "error",
                    "training.differential_guidance",
                    str(exc),
                    label="Differential Guidance",
                    page="techniques",
                )
            )
        if t.ltx2_mode == "audio" or t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "training.differential_guidance",
                    "Differential Guidance requires a video/main prediction loss and cannot be used with audio-only training.",
                    label="Differential Guidance",
                    page="techniques",
                )
            )
        if t.hfato:
            errors.append(
                _make_issue(
                    "error",
                    "training.differential_guidance",
                    "Differential Guidance cannot be combined with HFATO because HFATO replaces the video target loss.",
                    label="Differential Guidance",
                    page="techniques",
                )
            )

    if t.keyframe_endpoint_training:
        keyframe_probs = [
            ("training.keyframe_first_frame_p", "Keyframe First Frame Probability", t.keyframe_first_frame_p),
            ("training.keyframe_last_frame_p", "Keyframe Last Frame Probability", t.keyframe_last_frame_p),
            ("training.keyframe_random_interior_p", "Keyframe Random Interior Probability", t.keyframe_random_interior_p),
        ]
        parsed_keyframe_probs: list[float] = []
        for field, label, raw_value in keyframe_probs:
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                value = float("nan")
            parsed_keyframe_probs.append(value)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                errors.append(
                    _make_issue(
                        "error",
                        field,
                        f"{label} must be a finite number in the inclusive range 0.0 to 1.0.",
                        label=label,
                        page="conditioning",
                    )
                )
        try:
            keyframe_max_random_interior = int(t.keyframe_max_random_interior)
        except (TypeError, ValueError):
            keyframe_max_random_interior = -1
        if keyframe_max_random_interior < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.keyframe_max_random_interior",
                    "Keyframe Max Random Interior must be at least 0.",
                    label="Keyframe Max Random Interior",
                    page="conditioning",
                )
            )
        if parsed_keyframe_probs == [0.0, 0.0, 0.0]:
            warnings.append(
                _make_issue(
                    "warning",
                    "training.keyframe_endpoint_training",
                    "Endpoint Keyframe Training is enabled, but all keyframe probabilities are 0.",
                    label="Endpoint Keyframe Training",
                    page="conditioning",
                )
            )

    if t.video_anchor_training:
        try:
            video_anchor_probability = float(t.video_anchor_probability)
        except (TypeError, ValueError):
            video_anchor_probability = float("nan")
        if not math.isfinite(video_anchor_probability) or not 0.0 <= video_anchor_probability <= 1.0:
            errors.append(
                _make_issue(
                    "error",
                    "training.video_anchor_probability",
                    "Video Anchor Probability must be a finite number in the inclusive range 0.0 to 1.0.",
                    label="Video Anchor Probability",
                    page="techniques",
                )
            )
        try:
            video_anchor_count = int(t.video_anchor_count)
        except (TypeError, ValueError):
            video_anchor_count = -1
        if video_anchor_count < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.video_anchor_count",
                    "Video Anchor Count must be at least 0.",
                    label="Video Anchor Count",
                    page="techniques",
                )
            )
        if str(t.video_anchor_strategy or "endpoints_random") == "random" and video_anchor_count < 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.video_anchor_count",
                    "Video Anchor Count must be at least 1 when Video Anchor Strategy is random.",
                    label="Video Anchor Count",
                    page="techniques",
                )
            )
        if t.ltx2_mode == "audio" or t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "training.video_anchor_training",
                    "Video Anchor Training requires a video-target training path and cannot be used with audio-only training.",
                    label="Video Anchor Training",
                    page="techniques",
                )
            )

    if not t.save_every_n_steps and not t.save_every_n_epochs:
        warnings.append(
            _make_issue(
                "warning",
                "training.save_every_n_epochs",
                "No checkpoint save frequency is set. Set Save Every N Epochs or Save Every N Steps to make checkpoint output explicit.",
                label="Checkpoint Save Frequency",
                page="training",
            )
        )

    if t.sample_two_stage and not (_has_text(t.spatial_upsampler_path) or _has_text(getattr(t, "temporal_upsampler_path", ""))):
        errors.append(
            _make_issue(
                "error",
                "training.spatial_upsampler_path",
                "Spatial or Temporal Upsampler Path is required when Two-Stage sampling is enabled.",
                label="Upsampler Path",
                page="training",
            )
        )

    sampling_enabled = bool(t.sample_at_first or t.sample_every_n_steps or t.sample_every_n_epochs)
    has_inline_sample_prompts = _has_inline_training_sample_prompts(config)
    has_sample_prompt_source = _has_text(t.sample_prompts) or has_inline_sample_prompts

    if sampling_enabled and not has_sample_prompt_source:
        errors.append(
            _make_issue(
                "error",
                "training.sample_prompts",
                "Define sample prompts on the Samples page or set Sample Prompts File when training sampling is enabled.",
                label="Sample Prompts",
                page="training",
            )
        )

    if t.use_precached_sample_prompts and not has_sample_prompt_source:
        errors.append(
            _make_issue(
                "error",
                "training.sample_prompts",
                "Define sample prompts on the Samples page or set Sample Prompts File when Precached sample prompts is enabled.",
                label="Sample Prompts",
                page="training",
            )
        )

    sample_prompts_path = _resolve_project_path(config, t.sample_prompts)
    if sample_prompts_path is not None and not sample_prompts_path.exists():
        errors.append(
            _make_issue(
                "error",
                "training.sample_prompts",
                f"Sample Prompts file not found: {sample_prompts_path}",
                label="Sample Prompts",
                page="training",
            )
        )

    if sampling_enabled and not t.use_precached_sample_prompts and not _has_training_gemma_source(config):
        message = "Gemma Root or Gemma Safetensors is required for non-precached sample prompts."
        errors.append(_make_issue("error", "training.gemma_root", message, label="Gemma Root", page="training"))
        errors.append(_make_issue("error", "training.gemma_safetensors", message, label="Gemma Safetensors", page="training"))

    if has_sample_prompt_source and not sampling_enabled:
        warnings.append(
            _make_issue(
                "warning",
                "training.sample_prompts",
                "Sample Prompts are defined, but no sampling trigger is enabled.",
                label="Sample Prompts",
                page="training",
            )
        )

    if t.validate_every_n_steps or t.validate_every_n_epochs:
        if not config.dataset.validation_datasets:
            warnings.append(
                _make_issue(
                    "warning",
                    "dataset.validation_datasets",
                    "Validation frequency is set, but no validation datasets are configured.",
                    label="Validation Datasets",
                    page="dataset",
                )
            )

    if t.model_type != "minimax_h3" and _has_text(t.dataset_manifest):
        if config.dataset.datasets:
            warnings.append(
                _make_issue(
                    "warning",
                    "training.dataset_manifest",
                    "Dataset Manifest is set, so training datasets from the Dataset page will be ignored.",
                    label="Dataset Manifest",
                    page="training",
                )
            )
    else:
        if not config.dataset.datasets:
            errors.append(
                _make_issue(
                    "error",
                    "dataset.datasets",
                    "Add at least one training dataset or set Dataset Manifest.",
                    label="Training Datasets",
                    page="dataset",
                )
            )
        for index, entry in enumerate(config.dataset.datasets):
            _validate_dataset_entry(entry, index, errors=errors, warnings=warnings)

    return _build_report(errors, warnings)


def _validate_h3_full_finetune_config(config: ProjectConfig) -> dict[str, Any]:
    from musubi_tuner.gui_dashboard.h3_fft_advanced import (
        effective_h3_text_cache,
        h3_fft_parser,
        parse_h3_fft_advanced,
    )

    t = config.h3_full_finetune
    c = config.caching
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    def error(field: str, message: str) -> None:
        errors.append(_make_issue("error", f"h3_full_finetune.{field}", message, page="full_finetune"))

    try:
        advanced_tokens, advanced = parse_h3_fft_advanced(t.h3_advanced_options)
    except (ValueError, RuntimeError) as exc:
        advanced_tokens, advanced = [], {}
        error("h3_advanced_options", f"Invalid dense H3 advanced options: {exc}")

    from musubi_tuner.gui_dashboard.h3_training_validation import validate_attention_cache, validate_dense_options

    validate_dense_options(t, advanced, error)
    if not _has_text(t.h3_model):
        error("h3_model", "MiniMax H3 DiT checkpoint is required.")
    if not _has_text(t.output_dir):
        error("output_dir", "Output directory is required.")
    if not _has_text(t.output_name):
        error("output_name", "Output name is required.")
    use_shared_training = not _has_text(t.dataset_config)
    use_shared_validation = bool(t.validate_at_start or t.validate_every_n_steps) and not _has_text(t.validation_dataset_config)
    shared_rows = [
        *(config.dataset.datasets if use_shared_training else []),
        *(config.dataset.validation_datasets if use_shared_validation else []),
    ]
    if use_shared_training and not config.dataset.datasets:
        error("dataset_config", "Configure an H3 training dataset or provide a dataset config.")
    if use_shared_training:
        for index, entry in enumerate(config.dataset.datasets):
            _validate_h3_dataset_entry(entry, index, errors=errors, warnings=warnings, one_frame=t.h3_one_frame)
    if use_shared_validation:
        for index, entry in enumerate(config.dataset.validation_datasets):
            _validate_h3_dataset_entry(
                entry, index, errors=errors, warnings=warnings, collection="validation_datasets", one_frame=t.h3_one_frame
            )
            if entry.batch_size != 1:
                errors.append(
                    _make_issue(
                        "error",
                        f"dataset.validation_datasets[{index}].batch_size",
                        "H3 validation requires batch size 1.",
                        page="dataset",
                    )
                )
    effective_cache = None
    if use_shared_training or use_shared_validation:
        try:
            effective_cache = effective_h3_text_cache(c)
            if effective_cache._h3_gui_external_dataset:
                # The selected cache command targets a different dataset; its
                # options say nothing reliable about the GUI dataset's caches.
                effective_cache = None
        except (ValueError, argparse.ArgumentError) as exc:
            errors.append(
                _make_issue("error", "caching.cache_text_extra_args", f"Invalid text-cache options: {exc}", page="caching")
            )
    compatible_tasks = {"t2va", "i2va", "fl2va", "l2va"} if t.h3_training_mode == "fl2va" else {t.h3_training_mode}
    if shared_rows and effective_cache is not None and effective_cache.task not in compatible_tasks:
        errors.append(
            _make_issue(
                "error", "caching.h3_task", "H3 text-cache task is incompatible with the FFT training mode.", page="caching"
            )
        )
    if effective_cache is not None:
        identity = (
            ("h3_reference_route", advanced.get("h3_reference_route", "dual"), effective_cache.h3_reference_route),
            ("h3_max_caption_tokens", advanced.get("h3_max_caption_tokens", 0), effective_cache.h3_max_caption_tokens),
            (
                "h3_text_visual_max_pixels",
                advanced.get("h3_text_visual_max_pixels", effective_cache.h3_text_visual_max_pixels),
                effective_cache.h3_text_visual_max_pixels,
            ),
            ("reference_video_fps", c.h3_reference_video_fps, effective_cache.reference_video_fps),
        )
        for name, requested, cached in identity:
            if requested != cached:
                error("h3_advanced_options", f"FFT {name}={requested!r} must match the configured text cache ({cached!r}).")
    if advanced.get("h3_text_visual_max_pixels", c.h3_text_visual_max_pixels) < 0:
        error("h3_advanced_options", "H3 text visual max pixels must be non-negative.")
    if shared_rows and effective_cache is not None and advanced.get("h3_caption_dropout_rate", 0) > 0:
        if not effective_cache.cache_guidance_empty:
            error("h3_advanced_options", "Caption dropout requires text caches with empty guidance conditioning.")
    if advanced.get("h3_adaln_rank") is not None and advanced["h3_adaln_rank"] < 1:
        error("h3_advanced_options", "H3 AdaLN rank must be at least one.")
    video_weight = advanced.get("h3_video_loss_weight", 1.0)
    audio_weight = advanced.get("h3_audio_loss_weight", 1.0)
    for row in shared_rows:
        target_mode = "video" if row.type == "image" else "audio" if row.type == "audio" else row.h3_target_modalities
        if not ((target_mode in {"av", "video"} and video_weight > 0) or (target_mode in {"av", "audio"} and audio_weight > 0)):
            error("h3_advanced_options", f"The {target_mode} dataset has no enabled modality loss.")
    mask_mode = advanced.get("h3_mask_mode", "off")
    if mask_mode == "dataset":
        if any(
            row.type != "audio"
            and row.h3_target_modalities != "audio"
            and row.directory.strip()
            and not row.conditioning_mask_directory.strip()
            and not row.jsonl_file.strip()
            for row in shared_rows
        ):
            error("h3_advanced_options", "Dataset mask mode needs a conditioning mask for every visual dataset.")
    elif any(_has_text(row.conditioning_mask_directory) for row in shared_rows):
        error("h3_advanced_options", "Datasets with conditioning masks require --h3_mask_mode dataset.")
    if advanced.get("h3_target_noise_coupling") == "shared" and use_shared_training:
        if not any(row.type == "image" and row.fp_1f_target_indices is not None for row in config.dataset.datasets):
            error("h3_advanced_options", "Shared target noise requires a training image dataset with target slot indices.")
    if advanced.get("h3_validation_field_probe"):
        if not (_has_text(t.validation_dataset_config) or (use_shared_validation and config.dataset.validation_datasets)):
            error("h3_advanced_options", "The field probe requires a validation dataset.")
        if not t.validate_at_start and not (t.resume.strip() or t.autoresume):
            error(
                "h3_advanced_options", "The dense field probe needs validation at step zero or a resume with its saved reference."
            )
        if use_shared_validation and effective_cache is not None and not effective_cache.cache_guidance_empty:
            error("h3_advanced_options", "The field probe needs text caches with empty guidance conditioning.")
    if not math.isfinite(t.learning_rate) or t.learning_rate <= 0:
        error("learning_rate", "Learning rate must be finite and greater than zero.")
    if t.max_train_steps < 1:
        error("max_train_steps", "Maximum training steps must be positive.")
    if t.lr_warmup_steps < 0:
        error("lr_warmup_steps", "Warmup steps must be non-negative.")
    if t.gradient_accumulation_steps < 1:
        error("gradient_accumulation_steps", "Gradient accumulation must be at least one.")
    if not t.full_bf16:
        error("full_bf16", "H3 full fine-tuning requires BF16 weights.")
    try:
        optimizer_args = (
            _normalized_cli_args(t.optimizer_args)
            if _has_text(t.optimizer_args)
            else ["scale_parameter=False", "relative_step=False", "warmup_init=False"]
        )
        if _has_text(t.optimizer_args):
            shlex.split(t.optimizer_args, posix=False)
        values = {}
        for item in optimizer_args:
            parts = item.split("=")
            if len(parts) != 2 or not parts[0]:
                raise ValueError("optimizer arguments must use key=value")
            values[parts[0]] = ast.literal_eval(parts[1])
    except (ValueError, SyntaxError) as exc:
        values = {}
        error("optimizer_args", f"Invalid optimizer arguments: {exc}")
    unsupported_args = set(values) - {
        "eps",
        "clip_threshold",
        "decay_rate",
        "beta1",
        "weight_decay",
        "scale_parameter",
        "relative_step",
        "warmup_init",
    }
    if unsupported_args:
        error("optimizer_args", f"Unsupported Adafactor arguments: {', '.join(sorted(unsupported_args))}.")
    if values and (
        values.get("scale_parameter") is not False
        or values.get("relative_step") is not False
        or values.get("warmup_init", False) is not False
    ):
        error("optimizer_args", "Manual-LR Adafactor requires scale_parameter=False, relative_step=False and warmup_init=False.")
    if t.h3_apollo_mini:
        if not t.adafactor_triton:
            error("h3_apollo_mini", "APOLLO-Mini requires Triton Adafactor.")
        try:
            valid_apollo = values.get("beta1") is None and float(values.get("weight_decay", 0)) == 0
        except (ValueError, TypeError):
            valid_apollo = False
        if not valid_apollo:
            error("optimizer_args", "APOLLO-Mini requires beta1=None and weight_decay=0.")
    if not 0 <= t.blocks_to_swap < 50:
        error("blocks_to_swap", "H3 blocks to swap must be between 0 and 49.")
    if t.block_swap_ring_size < 1:
        error("block_swap_ring_size", "Ring size must be at least one.")
    if t.block_swap_trainable_ring and not (t.blocks_to_swap > 0 and t.use_pinned_memory_for_block_swap):
        error("block_swap_trainable_ring", "A trainable ring requires swapped blocks and pinned memory.")
    if t.h3_defer_ring_writeback and not t.block_swap_trainable_ring:
        error("h3_defer_ring_writeback", "Deferred writeback requires the trainable ring.")
    if t.h3_split_trainable_ring and not (t.block_swap_trainable_ring and t.block_swap_ring_size == 3 and t.blocks_to_swap <= 47):
        error("h3_split_trainable_ring", "The split ring requires a trainable ring with three effective slots.")
    if t.block_swap_pin_pool_blocks < 1 or (t.block_swap_pin_pool_blocks > 1 and not t.block_swap_trainable_ring):
        error("block_swap_pin_pool_blocks", "The pinned pool must be at least one; values above one require the trainable ring.")
    if t.h3_short_batch_swap or t.h3_short_batch_max_latent_frames:
        if not (
            t.block_swap_trainable_ring
            and 0 < t.h3_short_batch_swap < t.blocks_to_swap
            and t.h3_short_batch_max_latent_frames > 0
            and t.gradient_accumulation_steps == 1
        ):
            error(
                "h3_short_batch_swap",
                "Short-batch swapping needs a smaller positive swap count, a positive frame limit, a ring, and accumulation 1.",
            )
    if t.h3_multi_timestep_per_clip and (t.h3_immiscible or t.gradient_accumulation_steps != 1):
        error("h3_multi_timestep_per_clip", "Two timesteps per clip require accumulation 1 and cannot use immiscible noise.")
    if use_shared_training and t.h3_multi_timestep_per_clip and any(entry.batch_size != 1 for entry in config.dataset.datasets):
        error("h3_multi_timestep_per_clip", "Two timesteps per clip require dataset batch size 1.")
    if use_shared_training and t.h3_immiscible and any(entry.batch_size not in (1, 2) for entry in config.dataset.datasets):
        error("h3_immiscible", "Immiscible noise requires dataset batch size 1 or 2.")
    if (
        use_shared_training
        and (t.h3_immiscible or t.h3_multi_timestep_per_clip)
        and any(
            entry.type == "audio" or (entry.type != "image" and entry.h3_target_modalities == "audio")
            for entry in config.dataset.datasets
        )
    ):
        error("h3_immiscible" if t.h3_immiscible else "h3_multi_timestep_per_clip", "This option requires video latents.")
    if t.h3_attention_mxfp8 != "off" and t.h3_checkpoint_keep not in {"none", "attention"}:
        error("h3_checkpoint_keep", "MXFP8 attention supports checkpoint keep=none or attention.")
    if not 0 <= t.h3_quartet2_bf16_tail < 50:
        error("h3_quartet2_bf16_tail", "Quartet BF16 tail must be between 0 and 49 blocks.")
    if t.h3_quartet2_bf16_tail and not t.h3_quartet2_ffn:
        error("h3_quartet2_bf16_tail", "The BF16 tail requires Quartet-II FFN.")
    if t.h3_quartet2_ffn and t.h3_checkpoint_keep == "mlp":
        error("h3_checkpoint_keep", "Quartet-II FFN cannot use checkpoint keep=mlp.")
    for field in ("save_every_n_steps", "sample_every_n_steps", "validate_every_n_steps"):
        value = getattr(t, field)
        if value is not None and value < 1:
            error(field, "The interval must be positive.")
    if t.resume_from_huggingface and not _has_text(t.resume):
        error("resume", "A Hugging Face resume state requires a resume path.")
    if t.sample_every_n_steps and not _has_text(t.sample_prompts):
        error("sample_prompts", "Training-time sampling requires a prompt file.")
    if _has_text(t.sample_prompts):
        for field in ("h3_text_encoder", "h3_video_vae", "h3_audio_vae"):
            if not _has_text(getattr(c, field)):
                errors.append(
                    _make_issue(
                        "error",
                        f"caching.{field}",
                        "This cached-model path is required for training-time sampling.",
                        page="caching",
                    )
                )
        if c.h3_text_encoder_blocks_to_stream and c.h3_text_encoder_quantization in {"int8", "nf4"}:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_text_encoder_blocks_to_stream",
                    "Qwen block streaming cannot be combined with INT8/NF4.",
                    page="caching",
                )
            )
        if c.h3_nvfp4_scaled_mm and c.h3_text_encoder_quantization != "nvfp4_awq":
            errors.append(
                _make_issue(
                    "error", "caching.h3_nvfp4_scaled_mm", "NVFP4 scaled GEMM requires NVFP4/AWQ quantization.", page="caching"
                )
            )
    if (t.validate_at_start or t.validate_every_n_steps) and not (
        _has_text(t.validation_dataset_config) or config.dataset.validation_datasets
    ):
        error("validation_dataset_config", "Configure a validation dataset before scheduling validation.")
    if advanced_tokens or t.h3_linear_cache_blocks or t.h3_bf16_tma_dw:
        # Run the dense trainer's CPU argument gates on the actual generated
        # command. Placeholder paths avoid writing dashboard dataset exports.
        from musubi_tuner.gui_dashboard.command_builder import build_full_finetune_cmd

        try:
            from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer
        except Exception as exc:
            error("h3_advanced_options", f"Dense H3 trainer preflight unavailable ({type(exc).__name__}).")
            return _build_report(errors, warnings)

        shadow = config.model_copy(deep=True)
        # Avoid expanding rejected ranges or recompiling invalid patterns in the trainer.
        for issue in errors:
            if issue.get("field") in {"h3_full_finetune.h3_freeze_blocks", "h3_full_finetune.h3_freeze_params"}:
                setattr(shadow.h3_full_finetune, issue["field"].split(".")[-1], "")
        if use_shared_training:
            shadow.h3_full_finetune.dataset_config = "__h3_gui_training_dataset__.toml"
        if use_shared_validation and config.dataset.validation_datasets:
            shadow.h3_full_finetune.validation_dataset_config = "__h3_gui_validation_dataset__.toml"
        try:
            command = build_full_finetune_cmd(shadow)
            script = next(index for index, value in enumerate(command) if value.endswith("minimax_h3_train.py"))
            args = h3_fft_parser().parse_args(command[script + 1 :])
            validate_attention_cache(args, lambda _, message: error("h3_advanced_options", message))
            if args.h3_linear_cache_blocks and not args.gradient_checkpointing:
                error("h3_linear_cache_blocks", "Linear caching requires gradient checkpointing.")
            trainer = MiniMaxH3Trainer()
            trainer._validate_full_finetune_args(args)
            # The shared trainer opens validation TOML here. GUI validation
            # checks the selected source above; do not read remote or unwritten
            # dataset paths during this otherwise side-effect-free preflight.
            args.validation_dataset_config = None
            args.h3_validation_field_probe = False
            trainer.handle_model_specific_args(args)
        except (ValueError, TypeError, OSError, argparse.ArgumentError) as exc:
            error("h3_advanced_options", f"Dense H3 trainer preflight: {exc}")
    return _build_report(errors, warnings)


def validate_full_finetune_config(config: ProjectConfig) -> dict[str, Any]:
    """Validate GUI full fine-tune config before launch."""
    if config.full_finetune.backend == "minimax_h3":
        return _validate_h3_full_finetune_config(config)
    t = config.full_finetune
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    _validate_extra_args(t.extra_args, "full_finetune.extra_args", errors)
    effective_gemma_safetensors = _effective_gemma_safetensors(t.gemma_safetensors, config.default_gemma_safetensors, t.gemma_root)

    if not _has_full_finetune_checkpoint(config):
        errors.append(
            _make_issue(
                "error",
                "full_finetune.ltx2_checkpoint",
                "LTX-2 Checkpoint is required.",
                label="LTX-2 Checkpoint",
                page="full_finetune",
            )
        )

    if t.log_with == "tensorboard" and not _has_text(t.logging_dir):
        errors.append(
            _make_issue(
                "error",
                "full_finetune.logging_dir",
                "Log Dir is required when Logger is set to TensorBoard.",
                label="Log Dir",
                page="full_finetune",
            )
        )

    _validate_gemma_quantization_combo(
        errors=errors,
        gemma_load_in_8bit=t.gemma_load_in_8bit,
        gemma_load_in_4bit=t.gemma_load_in_4bit,
        gemma_safetensors=effective_gemma_safetensors,
        field_prefix="full_finetune",
        page="full_finetune",
    )

    if t.full_fp16 and t.full_bf16:
        message = "Full FP16 and Full BF16 cannot be enabled together."
        errors.append(_make_issue("error", "full_finetune.full_fp16", message, label="Full FP16", page="full_finetune"))
        errors.append(_make_issue("error", "full_finetune.full_bf16", message, label="Full BF16", page="full_finetune"))

    if getattr(t, "ltx2_compile_inner_blocks", False):
        if not t.compile:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_compile_inner_blocks",
                    "Compile inner LTX blocks requires torch.compile.",
                    label="Compile Inner LTX Blocks",
                    page="full_finetune",
                )
            )
        if t.blocks_to_swap not in (None, 0) or t.blockwise_checkpointing or t.gradient_checkpointing_cpu_offload:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_compile_inner_blocks",
                    "Compile inner LTX blocks requires resident weights and activations.",
                    label="Compile Inner LTX Blocks",
                    page="full_finetune",
                )
            )

    if getattr(t, "ltx2_bounded_activation_offload", False):
        conflicts = []
        if not t.gradient_checkpointing:
            conflicts.append("Gradient Checkpointing must be enabled")
        if t.gradient_checkpointing_cpu_offload:
            conflicts.append("Checkpoint CPU Offload")
        if t.blockwise_checkpointing:
            conflicts.append("Blockwise Checkpointing")
        if t.ltx2_partial_gradient_checkpointing:
            conflicts.append("Partial Gradient Checkpointing")
        if t.compile:
            conflicts.append("torch.compile")
        if t.ltx2_model_parallel:
            conflicts.append("Model Parallel")
        if t.ltx2_remote_stage:
            conflicts.append("Remote Stage")
        if conflicts:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_bounded_activation_offload",
                    "Bounded Activation Offload configuration conflict: " + ", ".join(conflicts) + ".",
                    label="Bounded Activation Offload",
                    page="full_finetune",
                )
            )
        max_inflight = t.ltx2_activation_offload_max_inflight
        keep_trailing = t.ltx2_activation_offload_keep_trailing
        min_mb = t.ltx2_activation_offload_min_mb
        if max_inflight is not None and max_inflight < 1:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_activation_offload_max_inflight",
                    "Activation offload maximum in-flight calls must be at least 1.",
                    label="Activation Offload In-Flight Limit",
                    page="full_finetune",
                )
            )
        if keep_trailing is not None and keep_trailing < 0:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_activation_offload_keep_trailing",
                    "Activation offload trailing block count cannot be negative.",
                    label="Activation Offload Trailing Blocks",
                    page="full_finetune",
                )
            )
        if min_mb is not None and min_mb < 0:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_activation_offload_min_mb",
                    "Activation offload minimum size cannot be negative.",
                    label="Activation Offload Minimum Size",
                    page="full_finetune",
                )
            )

    try:
        video_anchor_strength = float(t.video_anchor_strength)
    except (TypeError, ValueError):
        video_anchor_strength = float("nan")
    if not math.isfinite(video_anchor_strength) or not 0.0 <= video_anchor_strength <= 1.0:
        errors.append(
            _make_issue(
                "error",
                "full_finetune.video_anchor_strength",
                "Video Anchor Strength must be a finite number in the inclusive range 0.0 to 1.0.",
                label="Video Anchor Strength",
                page="full_finetune",
            )
        )
    elif video_anchor_strength != 1.0 and not t.ltx2_graded_conditioning:
        errors.append(
            _make_issue(
                "error",
                "full_finetune.ltx2_graded_conditioning",
                "Enable Graded Conditioning to use Video Anchor Strength below 1.0.",
                label="Graded Conditioning",
                page="full_finetune",
            )
        )

    if t.ltx2_causal_temporal_attention:
        if t.ltx2_mode == "audio" or t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_causal_temporal_attention",
                    "Causal Temporal Attention requires a video training path.",
                    label="Causal Temporal Attention",
                    page="full_finetune",
                )
            )
        if not t.sdpa:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_causal_temporal_attention",
                    "Causal Temporal Attention requires SDPA.",
                    label="Causal Temporal Attention",
                    page="full_finetune",
                )
            )

    try:
        soft_av_sigma = float(t.ltx2_soft_av_alignment_sigma)
    except (TypeError, ValueError):
        soft_av_sigma = float("nan")
    if not math.isfinite(soft_av_sigma) or soft_av_sigma <= 0.0:
        errors.append(
            _make_issue(
                "error",
                "full_finetune.ltx2_soft_av_alignment_sigma",
                "Soft AV Alignment Sigma must be finite and greater than zero.",
                label="Soft AV Alignment Sigma",
                page="full_finetune",
            )
        )
    if t.ltx2_soft_av_alignment:
        if t.ltx2_mode != "av" or t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_soft_av_alignment",
                    "Soft AV Alignment requires AV mode.",
                    label="Soft AV Alignment",
                    page="full_finetune",
                )
            )
        if not t.sdpa:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_soft_av_alignment",
                    "Soft AV Alignment requires SDPA.",
                    label="Soft AV Alignment",
                    page="full_finetune",
                )
            )

    if getattr(t, "int8_weights_w8a8", False):
        if not getattr(t, "int8_weights", False):
            message = "Int8 W8A8 requires Int8 Weights."
            errors.append(_make_issue("error", "full_finetune.int8_weights_w8a8", message, label="Int8 W8A8", page="full_finetune"))
            errors.append(_make_issue("error", "full_finetune.int8_weights", message, label="Int8 Weights", page="full_finetune"))
        if int(getattr(t, "int8_weights_group_size", 0) or 0) != 0:
            message = "Int8 W8A8 requires Int8 Weights Group Size = 0."
            errors.append(_make_issue("error", "full_finetune.int8_weights_w8a8", message, label="Int8 W8A8", page="full_finetune"))
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.int8_weights_group_size",
                    message,
                    label="Int8 Weights Group Size",
                    page="full_finetune",
                )
            )
        if float(getattr(t, "int8_weights_sparse_ratio", 0.0) or 0.0) != 0.0:
            message = "Int8 W8A8 requires Int8 Weights Sparse Ratio = 0."
            errors.append(_make_issue("error", "full_finetune.int8_weights_w8a8", message, label="Int8 W8A8", page="full_finetune"))
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.int8_weights_sparse_ratio",
                    message,
                    label="Int8 Weights Sparse Ratio",
                    page="full_finetune",
                )
            )

    if t.qgalore_full_ft:
        opt = str(t.optimizer_type or "").lower()
        qgalore_aliases = {
            "",
            "qgalore",
            "q_galore",
            "qgaloreadamw8bit",
            "q_galore_adamw8bit",
            "q-galore-adamw8bit",
            "qapollo",
            "q_apollo",
            "qapollo_adamw",
            "qapolloadamw",
            "q_apollo_adamw",
            "apollo_torch.qapolloadamw",
            "apollo_torch.q_apollo.adamw",
        }
        if opt not in qgalore_aliases:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.optimizer_type",
                    "Quantized full fine-tuning requires optimizer type QGaLoreAdamW8bit or QAPOLLOAdamW.",
                    label="Optimizer",
                    page="full_finetune",
                )
            )
        if not t.fused_backward_pass:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.fused_backward_pass",
                    "Q-GaLore full fine-tuning requires fused backward.",
                    label="Fused Backward",
                    page="full_finetune",
                )
            )
        if float(t.max_grad_norm or 0.0) != 0.0:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.max_grad_norm",
                    "Q-GaLore fused backward requires Max Grad Norm = 0.",
                    label="Max Grad Norm",
                    page="full_finetune",
                )
            )
        if t.fp8_base or t.fp8_scaled:
            message = "Q-GaLore full fine-tuning cannot be combined with FP8 base/scaled loading."
            errors.append(_make_issue("error", "full_finetune.fp8_base", message, label="FP8 Base", page="full_finetune"))
            errors.append(_make_issue("error", "full_finetune.fp8_scaled", message, label="FP8 Scaled", page="full_finetune"))
        if t.nf4_base:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.nf4_base",
                    "Q-GaLore full fine-tuning cannot be combined with NF4 base loading.",
                    label="NF4 Base",
                    page="full_finetune",
                )
            )

    return _build_report(errors, warnings)


def _has_remote_stage_server_checkpoint(config: ProjectConfig) -> bool:
    return _has_text(config.remote_stage_server.ltx2_checkpoint) or _has_text(config.default_ltx2_checkpoint)


def validate_remote_stage_server_config(config: ProjectConfig) -> dict[str, Any]:
    """Validate the remote stage server launcher config."""
    r = config.remote_stage_server
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if not _has_remote_stage_server_checkpoint(config):
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.ltx2_checkpoint",
                "LTX-2 Checkpoint is required.",
                label="LTX-2 Checkpoint",
                page="training",
            )
        )

    if _has_text(r.ltx2_checkpoint):
        checkpoint_path = _resolve_project_path(config, r.ltx2_checkpoint)
        if checkpoint_path is not None and not checkpoint_path.exists():
            errors.append(
                _make_issue(
                    "error",
                    "remote_stage_server.ltx2_checkpoint",
                    f"LTX-2 Checkpoint file not found: {checkpoint_path}",
                    label="LTX-2 Checkpoint",
                    page="training",
                )
            )

    if not _has_text(r.bind):
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.bind",
                "Bind host is required.",
                label="Bind",
                page="training",
            )
        )

    if not (0 < int(r.port) < 65536):
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.port",
                "Port must be in 1..65535.",
                label="Port",
                page="training",
            )
        )

    if not _has_text(r.device):
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.device",
                "Device is required.",
                label="Device",
                page="training",
            )
        )

    if r.split < 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.split",
                "Split block index must be >= 0.",
                label="Split",
                page="training",
            )
        )
    if r.end != -1 and r.end <= r.split:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.end",
                "End block index must be greater than Split, or left at -1.",
                label="End",
                page="training",
            )
        )

    if r.stage_only_device_placement and r.full_model_device_placement:
        message = "Stage-only device placement and full-model device placement cannot both be enabled."
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.stage_only_device_placement",
                message,
                label="Stage Only Device Placement",
                page="training",
            )
        )
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.full_model_device_placement",
                message,
                label="Full Model Device Placement",
                page="training",
            )
        )

    if r.block_only_load and r.full_model_device_placement:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.block_only_load",
                "Block-only load is incompatible with full-model device placement.",
                label="Block Only Load",
                page="training",
            )
        )

    if not r.trainable and r.trainable_scope != "auto":
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.trainable_scope",
                "Trainable scope requires trainable mode.",
                label="Trainable Scope",
                page="training",
            )
        )

    if r.int8_block_size <= 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.int8_block_size",
                "Int8 block size must be greater than 0.",
                label="Int8 Block Size",
                page="training",
            )
        )

    if r.nf4_block_size <= 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.nf4_block_size",
                "NF4 block size must be greater than 0.",
                label="NF4 Block Size",
                page="training",
            )
        )

    if r.split_attn_chunk_size < 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.split_attn_chunk_size",
                "Split-attention chunk size must be >= 0.",
                label="Split Attn Chunk Size",
                page="training",
            )
        )

    if r.ffn_chunk_size < 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.ffn_chunk_size",
                "FFN chunk size must be >= 0.",
                label="FFN Chunk Size",
                page="training",
            )
        )

    if r.network_lr is not None and r.network_lr <= 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.network_lr",
                "Network learning rate must be greater than 0.",
                label="Network LR",
                page="training",
            )
        )

    if r.learning_rate is not None and r.learning_rate <= 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.learning_rate",
                "Learning rate must be greater than 0.",
                label="Learning Rate",
                page="training",
            )
        )

    return _build_report(errors, warnings)


def validate_remote_stage_launcher_config(config: ProjectConfig) -> dict[str, Any]:
    """Validate the master-side SSH orchestration config."""
    launcher = config.remote_stage_launcher
    server = config.remote_stage_server
    training = config.training
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if not training.ltx2_remote_stage:
        errors.append(
            _make_issue(
                "error",
                "training.ltx2_remote_stage",
                "Enable Remote Stage before launching remote slaves.",
                label="Remote Stage",
                page="training",
            )
        )

    if not _has_text(launcher.remote_root):
        errors.append(
            _make_issue(
                "error",
                "remote_stage_launcher.remote_root",
                "Remote root path is required.",
                label="Remote Root",
                page="training",
            )
        )

    if not _has_text(launcher.remote_python):
        errors.append(
            _make_issue(
                "error",
                "remote_stage_launcher.remote_python",
                "Remote Python executable is required.",
                label="Remote Python",
                page="training",
            )
        )

    if not (0 < int(launcher.ssh_port) < 65536):
        errors.append(
            _make_issue(
                "error",
                "remote_stage_launcher.ssh_port",
                "SSH port must be in 1..65535.",
                label="SSH Port",
                page="training",
            )
        )

    if launcher.ready_timeout <= 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_launcher.ready_timeout",
                "Ready timeout must be greater than 0.",
                label="Ready Timeout",
                page="training",
            )
        )

    if launcher.ready_poll_interval <= 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_launcher.ready_poll_interval",
                "Ready poll interval must be greater than 0.",
                label="Ready Poll Interval",
                page="training",
            )
        )

    if server.bind in {"127.0.0.1", "localhost", "::1"}:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.bind",
                "Remote stage servers are bound to loopback only; remote orchestration will not be reachable from other machines.",
                label="Bind",
                page="training",
            )
        )

    try:
        specs, specs_error = _parse_remote_stage_specs(training.ltx2_remote_stage_specs)
    except Exception as exc:
        errors.append(
            _make_issue(
                "error",
                "training.ltx2_remote_stage_specs",
                str(exc),
                label="Remote Stage Specs",
                page="training",
            )
        )
        specs = []
    else:
        if specs_error is not None:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_specs",
                    specs_error,
                    label="Remote Stage Specs",
                    page="training",
                )
            )
        elif not specs and training.ltx2_remote_stage_split < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_split",
                    "Set either Remote Stage Specs or a single remote stage split before launching slaves.",
                    label="Remote Stage Split",
                    page="training",
                )
            )
        else:
            for idx, spec in enumerate(specs):
                host = spec[0]
                if host in {"127.0.0.1", "localhost", "::1"}:
                    errors.append(
                        _make_issue(
                            "error",
                            "training.ltx2_remote_stage_specs",
                            f"Remote stage spec {idx} targets loopback host {host!r}; use the machine's reachable LAN address or DNS name.",
                            label="Remote Stage Specs",
                            page="training",
                        )
                    )
                    break

    if launcher.ssh_extra_args:
        try:
            shlex.split(launcher.ssh_extra_args, posix=False)
        except ValueError as exc:
            errors.append(
                _make_issue(
                    "error",
                    "remote_stage_launcher.ssh_extra_args",
                    f"Invalid SSH extra args: {exc}",
                    label="SSH Extra Args",
                    page="training",
                )
            )

    return _build_report(errors, warnings)


def _validate_sample_prompt_path(
    config: ProjectConfig, raw_path: str | None, *, errors: list[dict[str, Any]], field: str, label: str, page: str
) -> None:
    sample_prompts_path = _resolve_project_path(config, raw_path)
    if sample_prompts_path is not None and not sample_prompts_path.exists():
        errors.append(
            _make_issue(
                "error",
                field,
                f"{label} file not found: {sample_prompts_path}",
                label=label,
                page=page,
            )
        )


def _validate_h3_cache_shards(c, errors: list[dict[str, Any]]) -> None:
    if c.h3_num_shards < 1:
        errors.append(
            _make_issue(
                "error",
                "caching.h3_num_shards",
                "H3 cache shard count must be at least 1.",
                label="H3 Cache Shards",
                page="caching",
            )
        )
    if c.h3_shard_index < 0 or c.h3_shard_index >= c.h3_num_shards:
        errors.append(
            _make_issue(
                "error",
                "caching.h3_shard_index",
                "H3 cache shard index must be between 0 and the shard count minus 1.",
                label="H3 Shard Index",
                page="caching",
            )
        )


def validate_cache_latents_config(config: ProjectConfig) -> dict[str, Any]:
    c = config.caching
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    _validate_extra_args(c.cache_latents_extra_args, "caching.cache_latents_extra_args", errors)
    if c.model_type == "minimax_h3":
        _validate_h3_cache_shards(c, errors)
        effective, route_error = _h3_cache_route_settings(c, route="latent")
        if route_error:
            errors.append(
                _make_issue("error", "caching.cache_latents_extra_args", f"Invalid cache arguments: {route_error}", page="caching")
            )
        _validate_h3_cache_image_sizing(effective, errors)
        requires_video, requires_audio = _h3_required_vaes(config)
        if (
            any(entry.fp_1f_clean_indices is not None for entry in (*config.dataset.datasets, *config.dataset.validation_datasets))
            and not effective.one_frame
        ):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_one_frame",
                    "Datasets with fp_1f_clean_indices require H3 one-frame caching.",
                    label="H3 One Frame",
                    page="caching",
                )
            )
        if requires_video and not _has_text(c.h3_video_vae):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_video_vae",
                    "MiniMax H3 video VAE is required by the configured visual targets or references.",
                    label="H3 Video VAE",
                    page="caching",
                )
            )
        if requires_audio and not _has_text(c.h3_audio_vae):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_audio_vae",
                    "MiniMax H3 audio VAE is required by the configured audio targets or references.",
                    label="H3 Audio VAE",
                    page="caching",
                )
            )
        if not config.dataset.datasets and not config.dataset.validation_datasets:
            errors.append(
                _make_issue(
                    "error",
                    "dataset.datasets",
                    "Add at least one H3 training or validation dataset before caching latents.",
                    label="Datasets",
                    page="dataset",
                )
            )
        for collection, rows in (
            ("datasets", config.dataset.datasets),
            ("validation_datasets", config.dataset.validation_datasets),
        ):
            for index, entry in enumerate(rows):
                _validate_h3_dataset_entry(
                    entry,
                    index,
                    errors=errors,
                    warnings=warnings,
                    collection=collection,
                    one_frame=effective.one_frame,
                )
        if effective.h3_image_mode != "none" and effective.task != "fl2va":
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_image_mode",
                    "H3 conditioned-image caching requires the FL2VA task.",
                    label="H3 Image Mode",
                    page="caching",
                )
            )
        if effective.one_frame and effective.h3_image_mode != "none":
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_one_frame",
                    "H3 native one-frame caching cannot be combined with legacy conditioned-image mode.",
                    label="H3 One Frame",
                    page="caching",
                )
            )
        if effective.h3_image_frame_count is not None and (
            effective.h3_image_frame_count < 5 or (effective.h3_image_frame_count - 5) % 17 != 0
        ):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_image_frame_count",
                    "H3 image frame count must satisfy frame_count % 17 == 5.",
                    label="H3 Image Frame Count",
                    page="caching",
                )
            )
        return _build_report(errors, warnings)

    if c.precache_sample_latents and not _has_any_sample_prompts(config):
        errors.append(
            _make_issue(
                "error",
                "caching.sample_prompts",
                "Define sample prompts on the Samples page or set an external prompts file before precaching sample latents.",
                label="Sample Prompts",
                page="caching",
            )
        )

    _validate_sample_prompt_path(
        config,
        c.sample_prompts,
        errors=errors,
        field="caching.sample_prompts",
        label="Caching Sample Prompts",
        page="caching",
    )
    _validate_sample_prompt_path(
        config,
        config.training.sample_prompts,
        errors=errors,
        field="training.sample_prompts",
        label="Sample Prompts",
        page="training",
    )

    return _build_report(errors, warnings)


def validate_cache_text_config(config: ProjectConfig) -> dict[str, Any]:
    c = config.caching
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    _validate_extra_args(c.cache_text_extra_args, "caching.cache_text_extra_args", errors)
    if c.model_type == "minimax_h3":
        _validate_h3_cache_shards(c, errors)
        effective, route_error = _h3_cache_route_settings(c)
        if route_error:
            errors.append(
                _make_issue("error", "caching.cache_text_extra_args", f"Invalid cache arguments: {route_error}", page="caching")
            )
        _validate_h3_cache_image_sizing(effective, errors)
        text_quantization, text_streams, scaled_mm, text_device, extra_error = _h3_conditioner_extra_args(
            c.cache_text_extra_args,
            c.h3_text_encoder_quantization,
            c.h3_text_encoder_blocks_to_stream,
            c.h3_nvfp4_scaled_mm,
            c.device,
            route="cache",
        )
        if extra_error:
            errors.append(
                _make_issue(
                    "error", "caching.cache_text_extra_args", f"Invalid text-cache extra arguments: {extra_error}", page="caching"
                )
            )
        if not _has_text(c.h3_text_encoder):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_text_encoder",
                    "MiniMax H3 text encoder is required.",
                    label="H3 Text Encoder",
                    page="caching",
                )
            )
        if c.h3_text_encoder_dtype != "bfloat16":
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_text_encoder_dtype",
                    "MiniMax H3 Qwen3-VL conditioning and cache outputs require bfloat16.",
                    label="H3 Text Encoder Dtype",
                    page="caching",
                )
            )
        if text_quantization != "none" and text_device and not text_device.lower().startswith("cuda"):
            errors.append(
                _make_issue(
                    "error",
                    "caching.device",
                    "MiniMax H3 quantized text-encoder modes require a CUDA device.",
                    label="Device",
                    page="caching",
                )
            )
        if not 0 <= text_streams <= 50:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_text_encoder_blocks_to_stream",
                    "H3 text-encoder streamed blocks must be between 0 and 50.",
                    label="H3 Text Encoder Blocks To Stream",
                    page="caching",
                )
            )
        if text_streams and text_quantization in {"int8", "nf4"}:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_text_encoder_blocks_to_stream",
                    "Qwen block streaming supports BF16 and NVFP4, not bitsandbytes INT8/NF4.",
                    label="H3 Text Encoder Blocks To Stream",
                    page="caching",
                )
            )
        if scaled_mm and text_quantization != "nvfp4_awq":
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_nvfp4_scaled_mm",
                    "H3 NVFP4 scaled_mm requires NVFP4/AWQ text-encoder quantization.",
                    label="H3 NVFP4 scaled_mm",
                    page="caching",
                )
            )
        if c.h3_text_visual_max_pixels < 0:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_text_visual_max_pixels",
                    "H3 text visual pixel cap must be non-negative.",
                    label="H3 Text Visual Max Pixels",
                    page="caching",
                )
            )
        if effective.h3_image_mode != "none" and effective.task != "fl2va":
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_image_mode",
                    "H3 conditioned-image text caching requires the FL2VA task.",
                    label="H3 Image Mode",
                    page="caching",
                )
            )
        if effective.one_frame and effective.h3_image_mode != "none":
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_one_frame",
                    "H3 native one-frame caching cannot be combined with legacy conditioned-image mode.",
                    label="H3 One Frame",
                    page="caching",
                )
            )
        if effective.h3_keyframe_visuals and effective.task != "t2va":
            errors.append(_make_issue("error", "caching.h3_keyframe_visuals", "Keyframe visuals require T2VA.", page="caching"))
        teacher = effective.teacher_conditions
        if teacher and effective.task != "t2va":
            errors.append(
                _make_issue("error", "caching.h3_teacher_conditions", "Teacher conditions require the T2VA task.", page="caching")
            )
        if teacher in {"first,last", "ref"} and effective.one_frame:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_teacher_conditions",
                    "First/last and reference teachers require video targets.",
                    page="caching",
                )
            )
        if teacher and effective.h3_keyframe_visuals:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_teacher_conditions",
                    "Teacher conditions cannot be combined with keyframe visuals.",
                    page="caching",
                )
            )
        if effective.h3_reference_route != "dual":
            allowed = effective.task in {"ref2va", "ref2va_omni"} or (effective.task == "fl2va" and effective.one_frame)
            if not allowed or effective.h3_image_mode != "none" or teacher:
                errors.append(
                    _make_issue(
                        "error",
                        "caching.h3_reference_route",
                        "A non-dual reference route requires Ref2VA or one-frame FL2VA and cannot be combined with image mode or teacher conditions.",
                        page="caching",
                    )
                )

        def incomplete_dop(settings):
            trigger = bool(settings.h3_dop_trigger.strip())
            prompt = bool(settings.h3_dop_class_prompt.strip())
            return (not trigger or prompt) if settings.h3_dop_caption_mode == "bare" else trigger != prompt

        if (
            incomplete_dop(c)
            or incomplete_dop(effective)
            or (effective.h3_dop_trigger.strip() and effective.task in {"ref2va", "ref2va_omni"})
        ):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_dop_caption_mode",
                    "DOP class mode requires both trigger and class prompt; bare mode requires only a trigger. DOP is unavailable for Ref2VA.",
                    page="caching",
                )
            )
        for collection, rows in (
            ("datasets", config.dataset.datasets),
            ("validation_datasets", config.dataset.validation_datasets),
        ):
            for index, entry in enumerate(rows):
                _validate_h3_dataset_entry(
                    entry, index, errors=errors, warnings=warnings, collection=collection, one_frame=effective.one_frame
                )
        return _build_report(errors, warnings)
    effective_gemma_safetensors = _effective_gemma_safetensors(c.gemma_safetensors, config.default_gemma_safetensors, c.gemma_root)

    if not _has_cache_text_checkpoint(config):
        errors.append(
            _make_issue(
                "error",
                "caching.ltx2_checkpoint",
                "LTX-2 Checkpoint is required.",
                label="LTX-2 Checkpoint",
                page="caching",
            )
        )
    if not _has_cache_text_gemma_source(config):
        message = "Gemma Root or Gemma Safetensors is required for text encoder caching."
        errors.append(_make_issue("error", "caching.gemma_root", message, label="Gemma Root", page="caching"))
        errors.append(_make_issue("error", "caching.gemma_safetensors", message, label="Gemma Safetensors", page="caching"))

    _validate_gemma_quantization_combo(
        errors=errors,
        gemma_load_in_8bit=c.gemma_load_in_8bit,
        gemma_load_in_4bit=c.gemma_load_in_4bit,
        gemma_safetensors=effective_gemma_safetensors,
        field_prefix="caching",
        page="caching",
    )

    if c.precache_sample_prompts and not _has_any_sample_prompts(config):
        errors.append(
            _make_issue(
                "error",
                "caching.sample_prompts",
                "Define sample prompts on the Samples page or set an external prompts file before precaching sample prompts.",
                label="Sample Prompts",
                page="caching",
            )
        )

    _validate_sample_prompt_path(
        config,
        c.sample_prompts,
        errors=errors,
        field="caching.sample_prompts",
        label="Caching Sample Prompts",
        page="caching",
    )
    _validate_sample_prompt_path(
        config,
        config.training.sample_prompts,
        errors=errors,
        field="training.sample_prompts",
        label="Sample Prompts",
        page="training",
    )

    return _build_report(errors, warnings)


def validate_cache_preview_config(config: ProjectConfig) -> dict[str, Any]:
    c = config.caching
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    preview_input = _effective_cache_preview_input(config)
    if not _has_text(preview_input):
        errors.append(
            _make_issue(
                "error",
                "caching.cache_preview_input",
                "Cache Preview Input is required, or at least one dataset must define a cache directory.",
                label="Cache Preview Input",
                page="caching",
            )
        )
    else:
        path = _resolve_project_path(config, preview_input)
        if path is not None and not path.exists():
            errors.append(
                _make_issue(
                    "error",
                    "caching.cache_preview_input",
                    f"Cache Preview Input not found: {path}",
                    label="Cache Preview Input",
                    page="caching",
                )
            )

    if c.cache_preview_decode and not _has_cache_text_checkpoint(config):
        errors.append(
            _make_issue(
                "error",
                "caching.ltx2_checkpoint",
                "LTX-2 Checkpoint is required when Decode Previews is enabled.",
                label="LTX-2 Checkpoint",
                page="caching",
            )
        )

    if c.cache_preview_limit is not None and c.cache_preview_limit < 1:
        errors.append(
            _make_issue(
                "error",
                "caching.cache_preview_limit",
                "Cache Preview Limit must be at least 1.",
                label="Preview Limit",
                page="caching",
            )
        )

    if c.cache_preview_fps <= 0:
        errors.append(
            _make_issue(
                "error",
                "caching.cache_preview_fps",
                "Cache Preview FPS must be greater than 0.",
                label="Preview FPS",
                page="caching",
            )
        )

    companion_roles = {part.strip().lower() for part in c.cache_preview_require_companions.split(",") if part.strip()}
    invalid_companion_roles = sorted(companion_roles - {"video", "audio", "text"})
    if invalid_companion_roles:
        errors.append(
            _make_issue(
                "error",
                "caching.cache_preview_require_companions",
                f"Unknown required companion role(s): {', '.join(invalid_companion_roles)}.",
                label="Required Companions",
                page="caching",
            )
        )

    if c.cache_preview_av_duration_tolerance < 0:
        errors.append(
            _make_issue(
                "error",
                "caching.cache_preview_av_duration_tolerance",
                "AV Duration Tolerance must be zero or greater.",
                label="AV Duration Tolerance",
                page="caching",
            )
        )

    return _build_report(errors, warnings)


def validate_inference_config(config: ProjectConfig) -> dict[str, Any]:
    i = config.inference
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    if i.model_type == "minimax_h3":
        from musubi_tuner.gui_dashboard.command_builder import _build_h3_inference_cmd
        from musubi_tuner.gui_dashboard.h3_inference_args import parse_h3_inference_args
        from musubi_tuner.minimax_h3.architecture import AUDIO_FLOW_SHIFT, VIDEO_FLOW_SHIFT

        _validate_h3_cache_route_identity(config, errors, warnings, consumer="inference")
        try:
            effective, parse_error = parse_h3_inference_args(_build_h3_inference_cmd(config)[3:])
        except ValueError as exc:
            effective, parse_error = None, str(exc)
        if parse_error:
            errors.append(_make_issue("error", "inference.extra_args", parse_error, page="inference"))
        if effective is not None:
            reference_fps = effective.reference_video_fps
            if (
                not math.isfinite(reference_fps)
                or reference_fps < 0
                or (effective.h3_reference_video_stride_rope and reference_fps == 0)
            ):
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_reference_video_fps",
                        "Reference FPS must be finite and non-negative, and positive with source-time RoPE.",
                        label="Reference Video FPS",
                        page="inference",
                    )
                )
        if not _has_text(i.h3_model) and (effective is None or effective.model == Path(".")):
            errors.append(
                _make_issue(
                    "error", "inference.h3_model", "MiniMax H3 model checkpoint is required.", label="H3 Model", page="inference"
                )
            )
        if effective is not None and not effective.from_file and not _has_text(effective.prompt):
            errors.append(
                _make_issue(
                    "error", "inference.prompt", "Enter a prompt or choose a prompt file.", label="Prompt", page="inference"
                )
            )
        elif effective is not None and effective.prompt and effective.from_file:
            errors.append(
                _make_issue("error", "inference.from_file", "A prompt file cannot be combined with a prompt.", page="inference")
            )
        if effective is not None:
            if effective.from_file and effective.inspect:
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_inspect",
                        "Inspect does not support prompt files; remove inspect or use a single prompt. Batch mode would generate files.",
                        page="inference",
                    )
                )
            sampler_error = None
            if not math.isfinite(effective.sde_eta) or not 0 <= effective.sde_eta <= 1:
                sampler_error = "SDE eta must be finite and between 0 and 1."
            elif not math.isfinite(effective.res_c2) or not 0 < effective.res_c2 <= 1:
                sampler_error = "RES node c2 must be finite and in (0, 1]."
            elif effective.sampler != "sde" and effective.sde_eta != 0:
                sampler_error = "SDE eta requires the SDE sampler."
            elif effective.sampler != "res_2s" and effective.res_c2 != 0.5:
                sampler_error = "RES node c2 requires the res_2s sampler."
            elif not all(math.isfinite(shift) and shift > 0 for shift in (effective.video_shift, effective.audio_shift)):
                sampler_error = "Video and audio flow shifts must be finite and positive."
            if sampler_error and not effective.inspect:
                errors.append(_make_issue("error", "inference.h3_sampler", sampler_error, page="inference"))
            references = (
                effective.reference_image
                or effective.reference_video
                or effective.reference_audio
                or effective.guide_image
                or effective.guide_video
                or effective.guide_audio
            )
            if (
                references
                and not effective.inspect
                and (
                    effective.sampler != "euler"
                    or effective.base_schedule != "linear"
                    or effective.sde_eta != 0.0
                    or effective.res_c2 != 0.5
                    or effective.video_shift != VIDEO_FLOW_SHIFT
                    or effective.audio_shift != AUDIO_FLOW_SHIFT
                )
            ):
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_sampler",
                        "Ref2VA requires Euler, a linear schedule, default flow shifts, eta 0, and c2 0.5.",
                        page="inference",
                    )
                )
            if not effective.inspect and len(effective.h3_learned_context_multiplier) > len(effective.h3_learned_context):
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_learned_context_multipliers",
                        "There cannot be more learned-context multipliers than context files.",
                        page="inference",
                    )
                )
            if not effective.inspect and not all(_finite_float32(value) for value in effective.h3_learned_context_multiplier):
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_learned_context_multipliers",
                        "Learned-context multipliers must be finite in float32.",
                        page="inference",
                    )
                )
            if effective.h3_target_noise_coupling == "shared" and not effective.from_file:
                try:
                    targets, _ = parse_one_frame_options(effective.one_frame)
                    if effective.frame_count != 1 or not isinstance(targets, tuple):
                        raise ValueError("Shared noise requires one-frame target_indices.")
                except ValueError as exc:
                    errors.append(_make_issue("error", "inference.h3_target_noise_coupling", str(exc), page="inference"))
        if effective is not None and not effective.inspect:
            required_components = [
                ("h3_text_encoder", effective.text_encoder, "H3 Text Encoder"),
                ("h3_video_vae", effective.vae, "H3 Video VAE"),
            ]
            image_output = (effective.h3_image_mode != "none" or effective.frame_count == 1) and (
                effective.output.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
            )
            if not effective.from_file and not image_output:
                required_components.append(("h3_audio_vae", effective.audio_vae, "H3 Audio VAE"))
            for field, value, label in required_components:
                if value is None:
                    errors.append(
                        _make_issue("error", f"inference.{field}", f"{label} is required.", label=label, page="inference")
                    )
        elif effective is None and not i.h3_inspect:
            for field, fallback, label in (
                ("h3_text_encoder", config.caching.h3_text_encoder, "H3 Text Encoder"),
                ("h3_video_vae", config.caching.h3_video_vae, "H3 Video VAE"),
            ):
                if not _has_text(getattr(i, field)) and not _has_text(fallback):
                    errors.append(
                        _make_issue("error", f"inference.{field}", f"{label} is required.", label=label, page="inference")
                    )
        if (
            effective is not None
            and not effective.from_file
            and effective.frame_count is None
            and effective.h3_image_mode == "none"
            and not 5 <= effective.duration <= 15
        ):
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_duration",
                    "MiniMax H3 duration must be between 5 and 15 seconds.",
                    label="Duration",
                    page="inference",
                )
            )
        if (
            effective is not None
            and not effective.from_file
            and effective.frame_count is not None
            and (effective.frame_count != 1 and (effective.frame_count < 5 or (effective.frame_count - 5) % 17))
        ):
            errors.append(
                _make_issue(
                    "error", "inference.h3_frame_count", "Frame count must be 1 or 5 plus a multiple of 17.", page="inference"
                )
            )
        if effective is not None and not effective.from_file and effective.frame_count == 1 and effective.h3_image_mode != "none":
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_one_frame",
                    "H3 native one-frame inference cannot be combined with legacy conditioned-image mode.",
                    label="H3 One Frame",
                    page="inference",
                )
            )
        if effective is not None and not effective.from_file and effective.one_frame is not None and effective.frame_count != 1:
            errors.append(
                _make_issue("error", "inference.h3_one_frame", "One-frame placement requires frame count 1.", page="inference")
            )
        if effective is not None and not effective.from_file:
            condition_images = effective.condition_image
            aliases = [path for path in (effective.first_frame, effective.last_frame) if path] if effective.frame_count == 1 else []
            if condition_images and aliases:
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_condition_images",
                        "Use ordered condition images or the first/last aliases, not both.",
                        label="Condition Images",
                        page="inference",
                    )
                )
            condition_count = len(condition_images or aliases)
            if condition_images and effective.frame_count != 1:
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_condition_images",
                        "One-frame condition images require H3 one-frame inference.",
                        label="Condition Images",
                        page="inference",
                    )
                )
            try:
                if effective.frame_count == 1:
                    _, control_indices = parse_one_frame_options(effective.one_frame)
                    if condition_count and (control_indices is None or len(control_indices) != condition_count):
                        raise ValueError(
                            f"one-frame inference has {condition_count} condition images but "
                            f"{0 if control_indices is None else len(control_indices)} control indices"
                        )
                    if not condition_count and control_indices is not None:
                        raise ValueError("one-frame control indices require condition images")
            except ValueError as exc:
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_one_frame_options",
                        str(exc),
                        label="One Frame Options",
                        page="inference",
                    )
                )
        if (i.width is None) != (i.height is None):
            errors.append(
                _make_issue(
                    "error",
                    "inference.width",
                    "H3 explicit canvas requires both width and height.",
                    label="H3 Canvas",
                    page="inference",
                )
            )
        if i.fp8_base and i.h3_int8_convrot_base:
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_int8_convrot_base",
                    "Choose scaled FP8 or pruned INT8 ConvRot, not both.",
                    label="H3 Quantized Base",
                    page="inference",
                )
            )
        if not 0 <= i.h3_blocks_to_swap <= 50:
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_blocks_to_swap",
                    "H3 inference block swap count must be between 0 and 50.",
                    label="H3 Blocks To Swap",
                    page="inference",
                )
            )
        if i.h3_block_swap_ring_size < 1:
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_block_swap_ring_size",
                    "H3 block-swap ring size must be at least 1.",
                    label="H3 Block Swap Ring Size",
                    page="inference",
                )
            )
        effective_text_quantization, effective_text_streams, effective_scaled_mm = i.effective_h3_text_encoder_settings(
            config.caching
        )
        effective_text_quantization, effective_text_streams, effective_scaled_mm, _, extra_error = _h3_conditioner_extra_args(
            i.extra_args, effective_text_quantization, effective_text_streams, effective_scaled_mm, i.device, route="inference"
        )
        if extra_error:
            errors.append(
                _make_issue("error", "inference.extra_args", f"Invalid inference extra arguments: {extra_error}", page="inference")
            )
        if not 0 <= effective_text_streams <= 50:
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_text_encoder_blocks_to_stream",
                    "H3 text-encoder streamed blocks must be between 0 and 50.",
                    label="H3 Text Encoder Blocks To Stream",
                    page="inference",
                )
            )
        if effective_text_streams and effective_text_quantization in {"int8", "nf4"}:
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_text_encoder_blocks_to_stream",
                    "Qwen block streaming supports BF16 and NVFP4, not bitsandbytes INT8/NF4.",
                    label="H3 Text Encoder Blocks To Stream",
                    page="inference",
                )
            )
        if effective_scaled_mm and effective_text_quantization != "nvfp4_awq":
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_nvfp4_scaled_mm",
                    "H3 NVFP4 scaled_mm requires NVFP4/AWQ text-encoder quantization.",
                    label="H3 NVFP4 scaled_mm",
                    page="inference",
                )
            )
        if i.h3_text_visual_max_pixels is not None and i.h3_text_visual_max_pixels < 0:
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_text_visual_max_pixels",
                    "H3 text visual pixel cap must be non-negative.",
                    label="H3 Text Visual Max Pixels",
                    page="inference",
                )
            )
        if effective is not None and not effective.from_file and effective.h3_image_mode == "first":
            if not _has_text(effective.first_frame):
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_first_frame",
                        "H3 first-image mode requires a first-frame image.",
                        label="First Frame",
                        page="inference",
                    )
                )
            if _has_text(effective.last_frame) and effective.last_frame != effective.first_frame:
                errors.append(
                    _make_issue(
                        "error",
                        "inference.h3_last_frame",
                        "H3 first-image mode does not accept a different last-frame image.",
                        label="Last Frame",
                        page="inference",
                    )
                )
        if (
            effective is not None
            and not effective.from_file
            and effective.h3_image_mode == "first_last"
            and not (_has_text(effective.first_frame) and _has_text(effective.last_frame))
        ):
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_image_mode",
                    "H3 first/last-image mode requires both endpoint images.",
                    label="H3 Image Mode",
                    page="inference",
                )
            )
        if (
            effective is not None
            and not effective.from_file
            and effective.h3_image_mode != "none"
            and effective.frame_count is None
            and (effective.h3_image_frame_count < 5 or (effective.h3_image_frame_count - 5) % 17 != 0)
        ):
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_image_frame_count",
                    "H3 image frame count must satisfy frame_count % 17 == 5.",
                    label="H3 Image Frame Count",
                    page="inference",
                )
            )
        if (
            effective is not None
            and not effective.from_file
            and effective.h3_image_mode != "none"
            and not (0 <= effective.h3_select_frame < (effective.frame_count or effective.h3_image_frame_count))
        ):
            errors.append(
                _make_issue(
                    "error",
                    "inference.h3_select_frame",
                    "H3 selected output frame must be inside the generated image-frame range.",
                    label="H3 Select Frame",
                    page="inference",
                )
            )
        if effective is not None and not effective.from_file and _has_text(effective.prompt):
            from musubi_tuner.minimax_h3_generate_video import request_from_args

            try:
                request_from_args(effective).validate(check_files=False)
            except (TypeError, ValueError) as exc:
                message = str(exc)
                lower = message.lower()
                if "reference-video" in lower or "reference_video_fps" in lower:
                    field = "inference.h3_reference_video_fps"
                elif "reference route" in lower:
                    field = "inference.h3_reference_route"
                elif "keyframe" in lower or "first frame may" in lower:
                    field = "inference.h3_keyframes"
                elif "guide" in lower:
                    field = "inference.h3_guide_images"
                elif "noise coupling" in lower:
                    field = "inference.h3_target_noise_coupling"
                elif "one-frame" in lower or "--one_frame" in lower or "condition_image" in lower:
                    field = "inference.h3_one_frame_options"
                elif "frame_count" in lower or "frame count" in lower:
                    field = "inference.h3_frame_count"
                elif "duration" in lower:
                    field = "inference.h3_duration"
                elif "--first_frame" in lower:
                    field = "inference.h3_first_frame"
                elif "--last_frame" in lower:
                    field = "inference.h3_last_frame"
                else:
                    field = "inference"
                if not any(issue.get("field") == field for issue in errors):
                    errors.append(_make_issue("error", field, message, page="inference"))
        return _build_report(errors, warnings)
    effective_gemma_safetensors = _effective_gemma_safetensors(i.gemma_safetensors, config.default_gemma_safetensors, i.gemma_root)

    if not _has_inference_checkpoint(config):
        errors.append(
            _make_issue(
                "error",
                "inference.ltx2_checkpoint",
                "LTX-2 Checkpoint is required.",
                label="LTX-2 Checkpoint",
                page="inference",
            )
        )

    if not _has_text(i.prompt) and not _has_text(i.from_file):
        message = "Prompt or Sample Prompts File is required."
        errors.append(_make_issue("error", "inference.prompt", message, label="Prompt", page="inference"))
        errors.append(_make_issue("error", "inference.from_file", message, label="Sample Prompts File", page="inference"))

    if (i.sample_two_stage or i.sampling_preset == "distilled_two_stage") and not (
        _has_text(i.spatial_upsampler_path) or _has_text(getattr(i, "temporal_upsampler_path", ""))
    ):
        errors.append(
            _make_issue(
                "error",
                "inference.spatial_upsampler_path",
                "Spatial or Temporal Upsampler Path is required when Two-Stage sampling is enabled.",
                label="Upsampler Path",
                page="inference",
            )
        )

    if i.use_precached_sample_prompts and not _has_text(i.from_file):
        errors.append(
            _make_issue(
                "error",
                "inference.from_file",
                "Sample Prompts File is required when Precached sample prompts is enabled.",
                label="Sample Prompts File",
                page="inference",
            )
        )

    sample_prompts_cache_path = _resolve_project_path(config, i.sample_prompts_cache)
    if i.use_precached_sample_prompts and sample_prompts_cache_path is not None and not sample_prompts_cache_path.exists():
        errors.append(
            _make_issue(
                "error",
                "inference.sample_prompts_cache",
                f"Sample Prompts Cache file not found: {sample_prompts_cache_path}",
                label="Sample Prompts Cache",
                page="inference",
            )
        )

    if not i.use_precached_sample_prompts and not _has_inference_gemma_source(config):
        message = "Gemma Root or Gemma Safetensors is required for inference."
        errors.append(_make_issue("error", "inference.gemma_root", message, label="Gemma Root", page="inference"))
        errors.append(_make_issue("error", "inference.gemma_safetensors", message, label="Gemma Safetensors", page="inference"))

    _validate_gemma_quantization_combo(
        errors=errors,
        gemma_load_in_8bit=i.gemma_load_in_8bit,
        gemma_load_in_4bit=i.gemma_load_in_4bit,
        gemma_safetensors=effective_gemma_safetensors,
        field_prefix="inference",
        page="inference",
    )

    _validate_sample_prompt_path(
        config,
        i.from_file,
        errors=errors,
        field="inference.from_file",
        label="Sample Prompts File",
        page="inference",
    )

    return _build_report(errors, warnings)


def _reward_routes(weights: dict[str, float]) -> dict[str, str]:
    """Map each selected reward name to its declared route (video|audio|sync)."""
    try:
        from musubi_tuner.ltx2_rewards import get_reward_cls
    except Exception:  # pragma: no cover - registry import should always succeed
        return {}
    routes: dict[str, str] = {}
    for name in weights:
        try:
            routes[name] = getattr(get_reward_cls(name), "route", "")
        except Exception:
            routes[name] = ""
    return routes


def validate_rl_config(config: ProjectConfig, phase: str | None = None) -> dict[str, Any]:
    """Validate the NFT/GRPO RL post-training config before launch.

    ``phase`` ("cache_rollouts" | "train_rl") selects which phase's path requirements to check;
    when omitted it falls back to ``config.rl.phase``. The dashboard passes it per process type so
    the Phase A and Phase B forms each validate their own phase independently.
    """
    rl = config.rl
    t = config.training
    rl_loss = getattr(rl, "rl_loss", "nft") or "nft"
    effective_phase = phase or rl.phase
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if not _has_training_checkpoint(config):
        errors.append(
            _make_issue(
                "error",
                "training.ltx2_checkpoint",
                "LTX-2 Checkpoint is required.",
                label="LTX-2 Checkpoint",
                page="rl",
            )
        )

    # Phase A may start from either an existing LoRA or a fresh adapter. Offline Phase B is stricter:
    # it must load the exact `old` snapshot that generated the cache, or the snapshot hash invariant
    # will fail before training.
    if effective_phase == "train_rl" and not rl.online and rl_loss != "refl" and not _has_text(t.network_weights):
        errors.append(
            _make_issue(
                "error",
                "training.network_weights",
                "Offline Phase B requires Network Weights to point at the Phase A `old` snapshot "
                "(the cache snapshot hash must match before training starts).",
                label="Network Weights",
                page="rl",
            )
        )
    elif effective_phase == "cache_rollouts" and not _has_text(t.network_weights):
        warnings.append(
            _make_issue(
                "warning",
                "training.network_weights",
                "Phase A will start from a fresh LoRA because Network Weights is empty. Set Save `old` "
                "Snapshot, then load that snapshot as Network Weights for Phase B.",
                label="Network Weights",
                page="rl",
            )
        )

    # Reward spec must be parseable and reference only registered rewards (incl. plugins).
    weights, reward_error = _parse_reward_spec_for_validation(rl.reward_fn, getattr(rl, "reward_plugins", ""))
    if reward_error is not None:
        errors.append(
            _make_issue(
                "error",
                "rl.reward_fn",
                f"Reward spec is invalid: {reward_error}",
                label="Reward Function",
                page="rl",
            )
        )
    elif not weights:
        errors.append(
            _make_issue(
                "error",
                "rl.reward_fn",
                "Reward spec must select at least one reward (e.g. 'hpsv3:1.0').",
                label="Reward Function",
                page="rl",
            )
        )
    else:
        # Branch-aware: audio/sync rewards need an audio-enabled (AV) transformer to route their
        # advantage to the audio branch.
        routes = _reward_routes(weights)
        needs_audio = {name for name, route in routes.items() if route in {"audio", "sync"}}
        if needs_audio and t.ltx2_mode == "video":
            errors.append(
                _make_issue(
                    "error",
                    "rl.reward_fn",
                    f"Reward(s) {sorted(needs_audio)} route to the audio/sync branch and require LTX2 Mode = av "
                    "(or audio). The narrow video-only RL path supports video-route rewards only.",
                    label="Reward Function",
                    page="rl",
                )
            )

    # refl (differentiable-reward backprop) is online-only and every reward must be differentiable.
    if rl_loss == "refl":
        if not _has_text(rl.rl_prompts):
            errors.append(
                _make_issue(
                    "error",
                    "rl.rl_prompts",
                    "refl (differentiable-reward backprop) generates rollouts inline and requires a Prompts "
                    "file (there is no rollout cache to replay).",
                    label="Prompts",
                    page="rl",
                )
            )
        if reward_error is None and weights:
            try:
                from musubi_tuner.ltx2_rewards import get_reward_cls

                blackbox = sorted(n for n in weights if getattr(get_reward_cls(n), "kind", "blackbox") != "differentiable")
            except Exception:
                blackbox = []
            if blackbox:
                errors.append(
                    _make_issue(
                        "error",
                        "rl.reward_fn",
                        f"refl backprops the reward, so every selected reward must be differentiable, but "
                        f"{blackbox} is/are black-box. Use a differentiable reward (e.g. latent_energy) or "
                        "switch to a policy-gradient rule (nft/rwr/dpo/ppo).",
                        label="Reward Function",
                        page="rl",
                    )
                )
        if getattr(rl, "refl_av", False) and t.ltx2_mode != "av":
            errors.append(
                _make_issue(
                    "error",
                    "rl.refl_av",
                    "AV ReFL requires LTX2 Mode = av.",
                    label="AV ReFL",
                    page="rl",
                )
            )
        if t.ltx2_mode == "av" and not getattr(rl, "refl_av", False):
            errors.append(
                _make_issue(
                    "error",
                    "rl.refl_av",
                    "Enable AV ReFL to use the refl update rule in AV mode.",
                    label="AV ReFL",
                    page="rl",
                )
            )

    # --reward_args must be parseable key=value entries.
    for entry in _split_cli_args(rl.reward_args):
        if "=" not in entry:
            errors.append(
                _make_issue(
                    "error",
                    "rl.reward_args",
                    f"Reward Args entry '{entry}' must be key=value.",
                    label="Reward Args",
                    page="rl",
                )
            )

    # K == GRPO group size: group-relative advantages need at least 2 samples for non-zero variance.
    if rl.rl_group_size < 2:
        errors.append(
            _make_issue(
                "error",
                "rl.rl_group_size",
                "RL Group Size (K) must be at least 2 for GRPO group-relative advantages.",
                label="RL Group Size",
                page="rl",
            )
        )

    # NFT coefficients
    if rl.nft_beta_mix <= 0.0:
        errors.append(_make_issue("error", "rl.nft_beta_mix", "NFT Beta Mix must be > 0.", label="NFT Beta Mix", page="rl"))
    if rl.nft_kl_beta < 0.0:
        errors.append(
            _make_issue(
                "error",
                "rl.nft_kl_beta",
                "Reference MSE Beta must be >= 0.",
                label="Reference MSE Beta",
                page="rl",
            )
        )
    if rl.nft_adv_clip_max <= 0.0:
        errors.append(
            _make_issue(
                "error",
                "rl.nft_adv_clip_max",
                "NFT Advantage Clip Max must be > 0.",
                label="NFT Adv Clip Max",
                page="rl",
            )
        )

    # Update-rule hyperparameters (only the active rule's value is used at train time).
    rl_loss = getattr(rl, "rl_loss", "nft") or "nft"
    if rl_loss == "rwr" and rl.rwr_temperature <= 0.0:
        errors.append(
            _make_issue("error", "rl.rwr_temperature", "RWR Temperature must be > 0.", label="RWR Temperature", page="rl")
        )
    if rl_loss == "dpo" and rl.dpo_beta <= 0.0:
        errors.append(_make_issue("error", "rl.dpo_beta", "DPO Beta must be > 0.", label="DPO Beta", page="rl"))
    if rl_loss == "ppo":
        if rl.ppo_clip_eps <= 0.0:
            errors.append(_make_issue("error", "rl.ppo_clip_eps", "PPO Clip Epsilon must be > 0.", label="PPO Clip Eps", page="rl"))
        if not (0.0 < getattr(rl, "rl_sde_eta", 1.0) <= 1.0):
            errors.append(
                _make_issue(
                    "error",
                    "rl.rl_sde_eta",
                    "SDE eta must be in (0, 1] for PPO: at eta=0 the step is deterministic and the PPO gradient is zero.",
                    label="SDE eta",
                    page="rl",
                )
            )

    if rl.rl_timesteps_per_sample < 1:
        errors.append(
            _make_issue(
                "error",
                "rl.rl_timesteps_per_sample",
                "RL Timesteps Per Sample must be at least 1.",
                label="RL Timesteps Per Sample",
                page="rl",
            )
        )
    if rl.rl_max_steps < 0:
        errors.append(
            _make_issue("error", "rl.rl_max_steps", "RL Max Steps must be >= 0 (0 = one pass).", label="RL Max Steps", page="rl")
        )

    # Phase-specific path requirements.
    if effective_phase == "cache_rollouts":
        if not _has_text(rl.rl_rollout_cache):
            errors.append(
                _make_issue(
                    "error",
                    "rl.rl_rollout_cache",
                    "Rollout Cache directory is required for Phase A (cache_rollouts).",
                    label="Rollout Cache",
                    page="rl",
                )
            )
        if not _has_text(rl.rl_prompts):
            errors.append(
                _make_issue(
                    "error",
                    "rl.rl_prompts",
                    "Prompts file is required for Phase A (cache_rollouts).",
                    label="RL Prompts",
                    page="rl",
                )
            )
        else:
            prompts_path = _resolve_project_path(config, rl.rl_prompts)
            if prompts_path is not None and not prompts_path.exists():
                errors.append(
                    _make_issue(
                        "error",
                        "rl.rl_prompts",
                        f"RL Prompts file not found: {prompts_path}",
                        label="RL Prompts",
                        page="rl",
                    )
                )
        if not _has_training_gemma_source(config):
            message = "Gemma Root or Gemma Safetensors is required to encode RL prompts in Phase A."
            errors.append(_make_issue("error", "training.gemma_root", message, label="Gemma Root", page="rl"))
            errors.append(_make_issue("error", "training.gemma_safetensors", message, label="Gemma Safetensors", page="rl"))
    else:  # train_rl
        if rl.online:
            if not _has_text(rl.rl_prompts):
                errors.append(
                    _make_issue(
                        "error",
                        "rl.rl_prompts",
                        "Prompts file is required for online RL training.",
                        label="RL Prompts",
                        page="rl",
                    )
                )
            warnings.append(
                _make_issue(
                    "warning",
                    "rl.online",
                    "Online RL is experimental and not cleanly VRAM-flat. Prefer the offline (cache replay) path: "
                    "run Phase A (cache_rollouts) then Phase B with a rollout cache.",
                    label="Online RL",
                    page="rl",
                )
            )
        else:
            if not _has_text(rl.rl_rollout_cache):
                errors.append(
                    _make_issue(
                        "error",
                        "rl.rl_rollout_cache",
                        "Rollout Cache directory is required for offline Phase B (train_rl). "
                        "Generate it with Phase A, or enable Online RL.",
                        label="Rollout Cache",
                        page="rl",
                    )
                )

    return _build_report(errors, warnings)


def validate_slider_config(config: ProjectConfig) -> dict[str, Any]:
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    t = config.training
    s = config.slider
    if t.model_type != "minimax_h3":
        return _build_report(errors, warnings)
    from musubi_tuner.gui_dashboard.h3_training_validation import validate_h3_training_options

    validate_h3_training_options(config, errors, warnings, method="slider")

    def error(field: str, message: str) -> None:
        errors.append(_make_issue("error", field, message, page="training"))

    if t.h3_training_type not in {"lora", "slider"}:
        error("training.h3_training_type", "H3 sliders train a LoRA; select Slider LoRA or LoRA adapter.")
    elif t.h3_lora_owned_2d and _h3_owned_2d_sds_conflict(t.network_args, t.extra_args):
        error("training.h3_lora_owned_2d", "Owned 2-D LoRA does not support SDS-LoRA.")
    if not _has_text(t.h3_model):
        error("training.h3_model", "Select an H3 DiT checkpoint for slider training.")
    if s.mode == "text":
        valid_targets = [
            target
            for target in s.targets
            if _has_text(target.positive) and _has_text(target.negative) and _has_text(target.target_class)
        ]
        if not valid_targets:
            error(
                "slider.targets",
                "Text H3 sliders require positive, negative, and target-class prompts.",
            )
        if not _has_text(config.caching.h3_text_encoder):
            error("caching.h3_text_encoder", "Text H3 sliders require a Qwen3-VL text encoder checkpoint.")
        if s.latent_frames <= 0:
            error("slider.latent_frames", "H3 slider latent frames must be positive.")
        if s.latent_height % 32 or s.latent_width % 32:
            error("slider.latent_height", "H3 synthetic width and height must be divisible by 32.")
        if s.target_modality in {"audio", "av"} and s.h3_audio_latent_frames <= 0:
            error("slider.h3_audio_latent_frames", "H3 audio latent frames must be positive.")
    else:
        if not _has_text(s.pos_cache_dir):
            error("slider.pos_cache_dir", "Paired H3 sliders require a positive cache directory.")
        if not _has_text(s.neg_cache_dir):
            error("slider.neg_cache_dir", "Paired H3 sliders require a negative cache directory.")
        if s.mode in {"ref2va", "ic_reference"} and not _has_text(s.reference_cache_dir):
            error("slider.reference_cache_dir", "Ref2VA sliders require a shared conditioning cache directory.")

    ref2va = s.mode in {"ref2va", "ic_reference"}
    if ref2va and t.h3_training_mode not in {"ref2va", "ref2va_omni"}:
        error("training.h3_training_mode", "Ref2VA sliders require the Ref2VA or Ref2VA Omni H3 family.")
    if not ref2va and t.h3_training_mode != "fl2va":
        error("training.h3_training_mode", "Text and paired-media sliders use the FL2VA H3 family.")

    conflicts = {
        "training.h3_caption_dropout_rate": t.h3_caption_dropout_rate > 0,
        "training.h3_observed_modality": t.h3_observed_modality is not None,
        "training.h3_mask_mode": t.h3_mask_mode != "off",
        "training.h3_mask_audio": t.h3_mask_audio,
        "training.h3_extension_video_frames": t.h3_extension_video_frames > 0,
        "training.h3_extension_audio_latents": t.h3_extension_audio_latents > 0,
        "training.crepa": t.crepa,
    }
    for field, enabled in conflicts.items():
        if enabled:
            error(field, "This ordinary-training objective is not combined with the H3 slider objective.")

    guidance_range: tuple[float, float] | None = None
    if t.h3_guidance_scale_range:
        pieces = [piece.strip() for piece in str(t.h3_guidance_scale_range).split(",")]
        try:
            bounds = tuple(float(piece) for piece in pieces)
        except ValueError:
            bounds = ()
        if len(bounds) != 2 or not all(math.isfinite(bound) for bound in bounds):
            error("training.h3_guidance_scale_range", "H3 guidance scale range must contain two finite numbers.")
        elif bounds[0] <= 1.0 or bounds[0] > bounds[1]:
            error("training.h3_guidance_scale_range", "H3 guidance scale range must satisfy 1 < LOWER <= UPPER.")
        else:
            guidance_range = (bounds[0], bounds[1])
        if t.h3_guidance_distillation_scale is not None:
            error(
                "training.h3_guidance_scale_range",
                "H3 guidance scale range replaces the single distillation scale; set one, not both.",
            )
    guidance_enabled = t.h3_guidance_distillation_scale is not None or guidance_range is not None
    if t.h3_guidance_distillation_scale is not None:
        scale = float(t.h3_guidance_distillation_scale)
        if not math.isfinite(scale) or scale <= 1.0:
            error(
                "training.h3_guidance_distillation_scale",
                "H3 guidance distillation scale must be finite and greater than 1.",
            )
    guidance_probability = float(t.h3_guidance_distillation_probability)
    if not math.isfinite(guidance_probability) or not 0 < guidance_probability <= 1:
        error(
            "training.h3_guidance_distillation_probability",
            "H3 guidance distillation probability must be finite and lie in (0, 1].",
        )
    elif guidance_probability < 1 and not guidance_enabled:
        error(
            "training.h3_guidance_distillation_probability",
            "H3 guidance distillation probability requires a guidance scale.",
        )
    if t.h3_guidance_loss_form == "contrastive" and not guidance_enabled:
        error("training.h3_guidance_loss_form", "Contrastive H3 guidance loss requires a guidance scale.")
    if guidance_enabled and float(t.network_dropout or 0.0) > 0:
        error("training.network_dropout", "H3 guidance training is incompatible with network dropout.")
    preservation_weight = float(t.h3_base_preservation_loss_weight)
    if not math.isfinite(preservation_weight) or preservation_weight < 0:
        error(
            "training.h3_base_preservation_loss_weight",
            "H3 base preservation loss weight must be finite and non-negative.",
        )
    preservation_probability = float(t.h3_base_preservation_probability)
    if not math.isfinite(preservation_probability) or not 0 < preservation_probability <= 1:
        error(
            "training.h3_base_preservation_probability",
            "H3 base preservation probability must be finite and lie in (0, 1].",
        )
    if not guidance_enabled and t.h3_guidance_null_source != "live":
        error("training.h3_guidance_null_source", "H3 guidance null source requires a guidance scale.")
    if not guidance_enabled and t.h3_guidance_cfg_zero:
        error("training.h3_guidance_cfg_zero", "H3 guidance CFG-Zero rescaling requires a guidance scale.")
    if s.mode != "text" and guidance_enabled and not config.caching.h3_cache_guidance_empty:
        error("caching.h3_cache_guidance_empty", "Paired H3 slider guidance requires cached empty-text conditioning.")
    if s.mode == "text" and t.h3_fuse_frozen_teachers:
        error(
            "training.h3_fuse_frozen_teachers",
            "Fused frozen teachers are not available for online text-slider conditioning.",
        )
    elif t.h3_fuse_frozen_teachers and (not guidance_enabled or t.h3_guidance_null_source != "frozen" or preservation_weight <= 0):
        error(
            "training.h3_fuse_frozen_teachers",
            "Fused H3 teachers require frozen null guidance and active base preservation.",
        )
    return _build_report(errors, warnings)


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
