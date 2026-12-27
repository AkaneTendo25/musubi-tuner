from __future__ import annotations

import argparse
import math
import shlex
from typing import Any

from musubi_tuner.gui_dashboard.project_schema import DatasetEntry, ProjectConfig
from musubi_tuner.minimax_h3.one_frame import validate_target_slot_indices
from musubi_tuner.minimax_h3.options import validate_reference_image_short_edge, validate_reference_image_sizing

from .common import (
    _dataset_source_label,
    _has_text,
    _make_issue,
    _normalized_cli_args,
    _reference_modalities,
    _validate_dataset_entry,
)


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
        parser.add_argument("--h3_text_visual_max_tokens", type=int)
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
