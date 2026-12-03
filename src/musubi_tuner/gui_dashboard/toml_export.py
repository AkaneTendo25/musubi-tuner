"""TOML serialization for dataset and slider configs."""

from __future__ import annotations

import json
from pathlib import Path

try:
    import tomli_w
except ImportError:
    tomli_w = None

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None

from musubi_tuner.gui_dashboard.project_schema import ProjectConfig


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        items = ", ".join(_toml_value(i) for i in v)
        return f"[{items}]"
    return str(v)


def _render_toml_fallback(doc: dict) -> str:
    """Simple TOML renderer for when tomli_w is not available."""
    lines = []

    if "general" in doc:
        lines.append("[general]")
        for k, v in doc["general"].items():
            lines.append(f"{k} = {_toml_value(v)}")
        lines.append("")

    for section_name in ("datasets", "validation_datasets"):
        if section_name not in doc:
            continue
        for entry in doc[section_name]:
            lines.append(f"[[{section_name}]]")
            for k, v in entry.items():
                lines.append(f"{k} = {_toml_value(v)}")
            lines.append("")

    return "\n".join(lines)


def render_toml(doc: dict) -> str:
    if tomli_w is not None:
        return tomli_w.dumps(doc)
    return _render_toml_fallback(doc)


def _default_cache_directory(entry) -> str:
    if entry.cache_directory:
        return entry.cache_directory
    if entry.directory:
        return str(Path(entry.directory) / "cache")
    if entry.jsonl_file:
        return str(Path(entry.jsonl_file).parent / "cache")
    return ""


def _split_path_list(raw: str) -> list[str]:
    if not raw:
        return []
    values: list[str] = []
    seen: set[str] = set()
    normalized = raw.replace(";", "\n").replace(",", "\n")
    for part in normalized.splitlines():
        candidate = part.strip()
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        values.append(candidate)
    return values


def _split_reference_modalities(raw: str) -> list[str]:
    if not raw or not raw.strip():
        return []
    parts = raw.replace(",", ";").split(";")
    if any(not part.strip() for part in parts):
        raise ValueError("H3 per-reference roles must not contain empty entries")
    values = [part.strip().lower() for part in parts]
    invalid = sorted({value for value in values if value not in {"av", "video", "audio"}})
    if invalid:
        raise ValueError(f"H3 per-reference roles must be av, video, or audio, got {invalid}")
    return values


def _merge_path_values(*groups: list[str]) -> list[str]:
    values: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for value in group:
            if value in seen:
                continue
            seen.add(value)
            values.append(value)
    return values


def _dataset_entry_to_dict(entry) -> dict:
    """Convert a DatasetEntry to a TOML-ready dict."""
    d: dict = {}
    # Directory or JSONL source
    if entry.jsonl_file:
        key_prefix = {"video": "video", "image": "image", "audio": "audio"}[entry.type]
        d[f"{key_prefix}_jsonl_file"] = entry.jsonl_file
    else:
        if entry.type == "video":
            d["video_directory"] = entry.directory
        elif entry.type == "image":
            d["image_directory"] = entry.directory
        elif entry.type == "audio":
            d["audio_directory"] = entry.directory

    d["cache_directory"] = _default_cache_directory(entry)
    if getattr(entry, "latent_cache_directory", ""):
        d["latent_cache_directory"] = entry.latent_cache_directory
    reference_cache_directories = _merge_path_values(
        [entry.reference_cache_directory] if entry.reference_cache_directory else [],
        _split_path_list(getattr(entry, "extra_reference_cache_directories", "")),
    )
    if len(reference_cache_directories) == 1:
        d["reference_cache_directory"] = reference_cache_directories[0]
    elif len(reference_cache_directories) > 1:
        d["reference_cache_directories"] = reference_cache_directories
    reference_frames = getattr(entry, "reference_frames", None)
    if entry.type != "audio" and reference_frames is not None:
        d["reference_frames"] = int(reference_frames)

    reference_audio_cache_directories = _merge_path_values(
        [entry.reference_audio_cache_directory] if getattr(entry, "reference_audio_cache_directory", "") else [],
        _split_path_list(getattr(entry, "extra_reference_audio_cache_directories", "")),
    )
    if len(reference_audio_cache_directories) == 1:
        d["reference_audio_cache_directory"] = reference_audio_cache_directories[0]
    elif len(reference_audio_cache_directories) > 1:
        d["reference_audio_cache_directories"] = reference_audio_cache_directories

    reference_directories = _merge_path_values(
        [entry.control_directory] if entry.control_directory else [],
        _split_path_list(getattr(entry, "extra_control_directories", "")),
    )
    if reference_directories:
        if reference_cache_directories:
            if len(reference_directories) == 1:
                d["reference_directory"] = reference_directories[0]
            else:
                d["reference_directories"] = reference_directories
        else:
            if len(reference_directories) == 1:
                d["control_directory"] = reference_directories[0]
            else:
                raise ValueError(
                    "Multiple control/reference directories require matching reference cache directories. "
                    "Dataset TOML supports one control_directory without reference caches."
                )

    reference_audio_directories = _merge_path_values(
        [entry.reference_audio_directory] if getattr(entry, "reference_audio_directory", "") else [],
        _split_path_list(getattr(entry, "extra_reference_audio_directories", "")),
    )
    if len(reference_audio_directories) == 1:
        d["reference_audio_directory"] = reference_audio_directories[0]
    elif len(reference_audio_directories) > 1:
        d["reference_audio_directories"] = reference_audio_directories

    # Latent guides — only emitted when the source directory is set so existing
    # TOMLs without these fields stay byte-identical.
    if getattr(entry, "latent_idx_guide_directory", ""):
        d["latent_idx_guide_directory"] = entry.latent_idx_guide_directory
        if getattr(entry, "latent_idx_guide_cache_directory", ""):
            d["latent_idx_guide_cache_directory"] = entry.latent_idx_guide_cache_directory
        latidx_fi = getattr(entry, "latent_idx_guide_frame_idx", None)
        if latidx_fi is not None:
            d["latent_idx_guide_frame_idx"] = int(latidx_fi)
        latidx_st = getattr(entry, "latent_idx_guide_strength", None)
        if latidx_st is not None and float(latidx_st) != 1.0:
            d["latent_idx_guide_strength"] = float(latidx_st)
    if getattr(entry, "keyframe_guide_directory", ""):
        d["keyframe_guide_directory"] = entry.keyframe_guide_directory
        if getattr(entry, "keyframe_guide_cache_directory", ""):
            d["keyframe_guide_cache_directory"] = entry.keyframe_guide_cache_directory
        kf_fi = getattr(entry, "keyframe_guide_frame_idx", None)
        if kf_fi is not None:
            d["keyframe_guide_frame_idx"] = int(kf_fi)
        kf_st = getattr(entry, "keyframe_guide_strength", None)
        if kf_st is not None and float(kf_st) != 1.0:
            d["keyframe_guide_strength"] = float(kf_st)

        # Multi-keyframe extras: parallel semicolon-separated lists in the GUI
        # (flat JSON friendly) become parallel TOML arrays. All four lists must
        # have the same length and parse cleanly; mismatches raise so the user
        # gets a clear error instead of a silently-dropped extras config.
        def _split_csv(s: str) -> list[str]:
            return [p.strip() for p in (s or "").replace(",", ";").split(";") if p.strip()]

        extra_dirs = _split_csv(getattr(entry, "keyframe_guide_extra_directories", ""))
        extra_caches = _split_csv(getattr(entry, "keyframe_guide_extra_cache_directories", ""))
        extra_fis = _split_csv(getattr(entry, "keyframe_guide_extra_frame_idxs", ""))
        extra_sts = _split_csv(getattr(entry, "keyframe_guide_extra_strengths", ""))
        any_set = any((extra_dirs, extra_caches, extra_fis, extra_sts))
        if any_set:
            if not (len(extra_dirs) == len(extra_caches) == len(extra_fis) == len(extra_sts)):
                raise ValueError(
                    "keyframe_guide_extra_* fields must all have the same number of entries (use ';' to separate). "
                    f"Got directories={len(extra_dirs)}, cache_directories={len(extra_caches)}, "
                    f"frame_idxs={len(extra_fis)}, strengths={len(extra_sts)}."
                )
            try:
                d["keyframe_guide_extra_directories"] = extra_dirs
                d["keyframe_guide_extra_cache_directories"] = extra_caches
                d["keyframe_guide_extra_frame_idxs"] = [int(x) for x in extra_fis]
                d["keyframe_guide_extra_strengths"] = [float(x) for x in extra_sts]
            except ValueError as exc:
                raise ValueError(
                    f"keyframe_guide_extra_frame_idxs / keyframe_guide_extra_strengths must parse as int / float: {exc}"
                ) from exc

    if entry.type != "audio":
        d["resolution"] = [entry.resolution_w, entry.resolution_h]
    d["batch_size"] = entry.batch_size
    d["num_repeats"] = entry.num_repeats
    d["caption_extension"] = entry.caption_extension
    if getattr(entry, "caption_field", ""):
        d["caption_field"] = entry.caption_field

    if getattr(entry, "loss_mask_directory", ""):
        d["loss_mask_directory"] = entry.loss_mask_directory
    if getattr(entry, "default_loss_mask_path", ""):
        d["default_loss_mask_path"] = entry.default_loss_mask_path
    if getattr(entry, "loss_mask_use_alpha", False):
        d["loss_mask_use_alpha"] = True
    if getattr(entry, "loss_mask_invert", False):
        d["loss_mask_invert"] = True

    if entry.type == "video":
        d["target_frames"] = [entry.target_frames]
        d["frame_extraction"] = entry.frame_extraction
        if entry.frame_sample is not None:
            d["frame_sample"] = entry.frame_sample
        if entry.max_frames is not None:
            d["max_frames"] = entry.max_frames
        if entry.frame_stride is not None:
            d["frame_stride"] = entry.frame_stride
        if entry.source_fps is not None:
            d["source_fps"] = entry.source_fps
        if entry.target_fps is not None:
            d["target_fps"] = entry.target_fps

    return d


def _h3_dataset_entry_to_dict(entry) -> dict:
    """Serialize one dashboard row using MiniMax H3's dataset extensions."""
    d = _dataset_entry_to_dict(entry)
    legacy_source_keys = {
        "control_directory",
        "reference_directory",
        "reference_directories",
        "reference_audio_directory",
        "reference_audio_directories",
    }
    found_legacy_sources = sorted(legacy_source_keys.intersection(d))
    if found_legacy_sources:
        raise ValueError(
            "MiniMax H3 dashboard datasets require explicit source image/video/audio directories; remove "
            + ", ".join(found_legacy_sources)
        )
    target_key = f"{entry.type}_directory"
    target_path = d.pop(target_key, None)
    if target_path:
        d[f"target_{entry.type}_directory"] = target_path
    if entry.type == "image":
        d["target_modalities"] = ["image"]
    elif entry.type == "audio":
        d["target_modalities"] = ["audio"]
        d["target_frames"] = [entry.target_frames]
    else:
        d["target_modalities"] = ["video", "audio"] if entry.h3_target_modalities == "av" else [entry.h3_target_modalities]
    if entry.h3_image_frame_count is not None:
        d["h3_image_frame_count"] = int(entry.h3_image_frame_count)
    if entry.fp_1f_clean_indices is not None:
        d["fp_1f_clean_indices"] = [int(value) for value in entry.fp_1f_clean_indices]
    if entry.fp_1f_target_index is not None:
        d["fp_1f_target_index"] = int(entry.fp_1f_target_index)
    if entry.fp_1f_target_indices is not None:
        d["fp_1f_target_indices"] = list(entry.fp_1f_target_indices)
    if entry.multiple_target:
        d["multiple_target"] = True
    if entry.qwen_control_directory:
        d["qwen_control_directory"] = entry.qwen_control_directory
    source_modalities = []
    for modality in ("image", "video", "audio"):
        path = getattr(entry, f"source_{modality}_directory", "")
        if path:
            d[f"source_{modality}_directory"] = path
            source_modalities.append(modality)
    video_mode = entry.source_video_audio_mode or ""
    fixed_role = entry.source_reference_modality or ""
    ordered_roles = _split_reference_modalities(entry.source_reference_modalities)
    if video_mode and video_mode not in {"video", "av", "audio"}:
        raise ValueError("H3 source_video_audio_mode must be video, av, or audio")
    if fixed_role and fixed_role not in {"av", "video", "audio"}:
        raise ValueError("H3 source_reference_modality must be av, video, or audio")
    if fixed_role and ordered_roles:
        raise ValueError("H3 source_reference_modality and source_reference_modalities are mutually exclusive")
    if video_mode and (fixed_role or ordered_roles):
        raise ValueError("H3 source video contribution mode cannot be combined with fixed/per-reference roles")
    if video_mode and (entry.source_video_audio_embedded or entry.source_video_audio_paired):
        raise ValueError("H3 source video contribution mode cannot be combined with embedded or paired source AV")
    if video_mode and not entry.source_video_directory:
        raise ValueError("H3 source video contribution mode requires a source video directory")
    if video_mode in {"av", "audio"} and entry.source_audio_directory:
        raise ValueError(f"H3 source video contribution mode {video_mode} cannot use a separate source audio directory")
    if video_mode == "av" and "audio" not in source_modalities:
        source_modalities.append("audio")
    elif video_mode == "audio":
        source_modalities = [modality for modality in source_modalities if modality != "video"]
        if "audio" not in source_modalities:
            source_modalities.append("audio")
    elif entry.source_video_audio_embedded and "audio" not in source_modalities:
        source_modalities.append("audio")
    if source_modalities:
        d["source_modalities"] = source_modalities
    if entry.source_video_audio_embedded:
        d["source_video_audio_embedded"] = True
    if entry.source_video_audio_paired:
        d["source_video_audio_paired"] = True
    if video_mode:
        d["source_video_audio_mode"] = video_mode
    if fixed_role:
        d["source_reference_modality"] = fixed_role
    if ordered_roles:
        d["source_reference_modalities"] = ordered_roles
    aligned_guides = [part.strip() for part in entry.aligned_guide_indices.replace(";", ",").split(",") if part.strip()]
    if aligned_guides:
        try:
            d["aligned_guide_indices"] = [int(value) for value in aligned_guides]
        except ValueError as error:
            raise ValueError("H3 aligned guide indices must be comma-separated integers") from error
    control_modalities = _split_path_list(entry.control_modalities)
    if entry.control_modality or control_modalities:
        raise ValueError(
            "MiniMax H3 fixed/per-reference control modality fields were removed; "
            "use the explicit source directories and AV toggles"
        )
    probabilities = (
        entry.control_modality_probability_av,
        entry.control_modality_probability_video,
        entry.control_modality_probability_audio,
    )
    if any(value is not None for value in probabilities):
        if fixed_role or ordered_roles:
            raise ValueError("H3 source modality probabilities cannot be combined with fixed/per-reference roles")
        if any(value is None for value in probabilities):
            raise ValueError("H3 control modality probabilities require AV, video, and audio values")
        d["source_modality_probabilities"] = [float(value) for value in probabilities]
    if getattr(entry, "conditioning_mask_directory", ""):
        d["conditioning_mask_directory"] = entry.conditioning_mask_directory
    return d


def build_dataset_toml_document(config: ProjectConfig) -> dict:
    doc: dict = {
        "general": {
            "enable_bucket": config.dataset.general.enable_bucket,
            "bucket_no_upscale": config.dataset.general.bucket_no_upscale,
        },
        "datasets": [_dataset_entry_to_dict(e) for e in config.dataset.datasets],
    }

    if config.dataset.validation_datasets:
        doc["validation_datasets"] = [_dataset_entry_to_dict(e) for e in config.dataset.validation_datasets]

    return doc


def build_h3_dataset_toml_document(config: ProjectConfig, *, include_training: bool, include_validation: bool) -> dict:
    """Build an H3 config, whose adapter reads every row from ``datasets``.

    The generic dashboard TOML keeps validation rows in ``validation_datasets``.
    H3's adapter intentionally accepts the standard Musubi ``datasets`` key only,
    so cache, training, and validation receive purpose-specific documents.
    """
    rows = []
    if include_training:
        rows.extend(config.dataset.datasets)
    if include_validation:
        rows.extend(config.dataset.validation_datasets)
    return {
        "general": {
            "enable_bucket": config.dataset.general.enable_bucket,
            "bucket_no_upscale": config.dataset.general.bucket_no_upscale,
        },
        "datasets": [_h3_dataset_entry_to_dict(entry) for entry in rows],
    }


def _write_dataset_toml(config: ProjectConfig, output_path: Path) -> Path:
    """Generate dataset_config.toml from project config and return path."""
    doc = build_dataset_toml_document(config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_toml(doc), encoding="utf-8")

    return output_path


def build_dataset_toml_path(config: ProjectConfig) -> Path:
    return Path(config.project_dir) / "dataset_config.toml"


def export_dataset_toml(config: ProjectConfig) -> Path:
    return _write_dataset_toml(config, build_dataset_toml_path(config))


def _write_h3_dataset_toml(config: ProjectConfig, output_path: Path, *, include_training: bool, include_validation: bool) -> Path:
    doc = build_h3_dataset_toml_document(
        config,
        include_training=include_training,
        include_validation=include_validation,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_toml(doc), encoding="utf-8")
    return output_path


def export_h3_cache_dataset_toml(config: ProjectConfig) -> Path:
    return _write_h3_dataset_toml(
        config,
        Path(config.project_dir) / "h3_cache_dataset_config.toml",
        include_training=True,
        include_validation=True,
    )


def export_h3_training_dataset_toml(config: ProjectConfig, *, output_path: Path | None = None) -> Path:
    return _write_h3_dataset_toml(
        config,
        output_path or Path(config.project_dir) / "h3_training_dataset_config.toml",
        include_training=True,
        include_validation=False,
    )


def export_h3_validation_dataset_toml(config: ProjectConfig, *, output_path: Path | None = None) -> Path:
    return _write_h3_dataset_toml(
        config,
        output_path or Path(config.project_dir) / "h3_validation_dataset_config.toml",
        include_training=False,
        include_validation=True,
    )


# ---- Conditioning recipe (composable [video]/[audio] conditions built in the GUI) ----


def conditioning_recipe_is_active(recipe) -> bool:
    """True when the structured recipe should drive --ltx2_conditioning_config.

    A recipe needs at least one condition or a frozen modality; ``enabled`` alone (or only a
    per_sample_loss override) is not enough, since the trainer requires a [video]/[audio] block.
    """
    if recipe is None or not getattr(recipe, "enabled", False):
        return False
    for mod in (recipe.video, recipe.audio):
        if mod.conditions or not mod.is_generated:
            return True
    return False


def _condition_to_dict(c, modality: str = "video") -> dict:
    """One condition -> a TOML-ready dict, emitting only the keys that apply to its type."""
    d: dict = {"type": c.type}
    if c.type == "extend":
        d["prefix"] = int(c.prefix or 0)
        d["suffix"] = int(c.suffix or 0)
        if c.probability is not None:
            d["probability"] = float(c.probability)
        if c.prefix_p is not None:
            d["prefix_p"] = float(c.prefix_p)
        if c.suffix_p is not None:
            d["suffix_p"] = float(c.suffix_p)
    elif c.type == "inpaint":
        if c.probability is not None:
            d["probability"] = float(c.probability)
        if c.invert:
            d["invert"] = True
        if float(c.threshold) != 0.5:
            d["threshold"] = float(c.threshold)
    elif c.type == "spatial_crop":
        if c.probability is not None:
            d["probability"] = float(c.probability)
        if c.invert:
            d["invert"] = True
    else:  # first_frame, reference
        # An audio reference takes no parameters (the reference-dropout dial is video-only); emitting a
        # probability on it makes the parser reject the recipe ("unknown key").
        if c.probability is not None and not (modality == "audio" and c.type == "reference"):
            d["probability"] = float(c.probability)
    return d


def build_conditioning_toml_document(recipe) -> dict:
    """Structured recipe -> a recipe-TOML document ({per_sample_loss?, video?, audio?})."""
    doc: dict = {}
    psl = getattr(recipe, "per_sample_loss", "auto")
    if psl == "on":
        doc["per_sample_loss"] = True
    elif psl == "off":
        doc["per_sample_loss"] = False
    for name, mod in (("video", recipe.video), ("audio", recipe.audio)):
        block: dict = {}
        if not mod.is_generated:
            block["is_generated"] = False
        conds = [_condition_to_dict(c, name) for c in mod.conditions]
        if conds:
            block["conditions"] = conds
        if block:
            doc[name] = block
    return doc


def render_conditioning_toml(doc: dict) -> str:
    """Render a recipe document to TOML (dedicated renderer for the nested array-of-tables; no
    tomli_w dependency so the recipe writes correctly regardless of the optional package)."""
    lines: list[str] = []
    for k, v in doc.items():
        if k in ("video", "audio"):
            continue
        lines.append(f"{k} = {_toml_value(v)}")
    if lines:
        lines.append("")
    for name in ("video", "audio"):
        block = doc.get(name)
        if not block:
            continue
        lines.append(f"[{name}]")
        if "is_generated" in block:
            lines.append(f"is_generated = {_toml_value(block['is_generated'])}")
        lines.append("")
        for cond in block.get("conditions", []):
            lines.append(f"[[{name}.conditions]]")
            lines.append(f"type = {_toml_value(cond['type'])}")
            for ck, cv in cond.items():
                if ck == "type":
                    continue
                lines.append(f"{ck} = {_toml_value(cv)}")
            lines.append("")
    return "\n".join(lines)


def export_conditioning_toml(config: ProjectConfig, recipe, filename: str = "conditioning_config.toml") -> Path:
    """Serialize the structured recipe to ``<project_dir>/<filename>`` and return the path."""
    doc = build_conditioning_toml_document(recipe)
    path = Path(config.project_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_conditioning_toml(doc), encoding="utf-8")
    return path


def _write_slider_toml(config: ProjectConfig, output_path: Path) -> Path:
    """Generate slider_config.toml from project config and return path."""
    s = config.slider
    h3 = config.training.model_type == "minimax_h3"
    mode = "ref2va" if h3 and s.mode in {"ref2va", "ic_reference"} else s.mode
    doc: dict = {
        "mode": mode,
        "guidance_strength": s.h3_guidance_strength if h3 else s.guidance_strength,
    }
    # anchor settings only matter for text mode; emit when anchors are present
    if s.mode == "text" and any((a.prompt or "").strip() for a in s.anchors):
        doc["anchor_strength"] = s.anchor_strength
        doc["anchor_cap_mult"] = s.anchor_cap_mult
    # batch_all_targets is text-mode only; emit when enabled
    if s.mode == "text" and s.batch_all_targets:
        doc["batch_all_targets"] = s.batch_all_targets
    if h3:
        doc["target_modality"] = s.target_modality
        doc["latent_frames"] = s.latent_frames
        doc["latent_height"] = max(2, s.latent_height // 16)
        doc["latent_width"] = max(2, s.latent_width // 16)
        doc["audio_latent_frames"] = s.h3_audio_latent_frames
    elif s.reference_modality:
        doc["reference_modality"] = s.reference_modality
    if s.pos_cache_dir:
        doc["positive_cache_dir" if h3 else "pos_cache_dir"] = s.pos_cache_dir
    if s.neg_cache_dir:
        doc["negative_cache_dir" if h3 else "neg_cache_dir"] = s.neg_cache_dir
    if s.text_cache_dir and not h3:
        doc["text_cache_dir"] = s.text_cache_dir
    if s.reference_cache_dir:
        doc["conditioning_cache_dir" if h3 else "reference_cache_dir"] = s.reference_cache_dir

    # Parse sample_slider_range
    try:
        doc["sample_slider_range"] = [float(x.strip()) for x in s.sample_slider_range.split(",")]
    except (ValueError, AttributeError):
        doc["sample_slider_range"] = [-2.0, -1.0, 0.0, 1.0, 2.0]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write TOML with targets as [[targets]] array
    lines = []
    for k, v in doc.items():
        lines.append(f"{k} = {_toml_value(v)}")
    lines.append("")

    if mode == "text":
        for target in s.targets:
            lines.append("[[targets]]")
            lines.append(f"positive = {_toml_value(target.positive)}")
            lines.append(f"negative = {_toml_value(target.negative)}")
            if target.target_class:
                lines.append(f"target_class = {_toml_value(target.target_class)}")
            lines.append(f"weight = {target.weight}")
            lines.append("")

        for anchor in s.anchors:
            if not (anchor.prompt or "").strip():
                continue
            lines.append("[[anchors]]")
            lines.append(f"prompt = {_toml_value(anchor.prompt)}")
            lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def build_slider_toml_path(config: ProjectConfig) -> Path:
    return Path(config.project_dir) / "slider_config.toml"
