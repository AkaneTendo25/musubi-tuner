"""Cache readiness scan API."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from musubi_tuner.dataset.architectures import ARCHITECTURE_MINIMAX_H3
from musubi_tuner.dataset.bucket import estimate_h3_bucket_tokens
from musubi_tuner.dataset.media_utils import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from musubi_tuner.gui_dashboard.project_schema import DatasetEntry, ProjectConfig

router = APIRouter(prefix="/api/cache", tags=["cache"])

ARCH = "ltx2"
AUDIO_EXTENSIONS = [".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus", ".wma"]


def _cache_layout(config: ProjectConfig) -> tuple[str, bool]:
    """Return the cache architecture suffix and whether audio is embedded.

    MiniMax H3 stores video and audio latents in one ``*_mmh3.safetensors``
    file. LTX-2 uses the historical ``*_ltx2`` layout and, when audio is
    enabled, writes a separate ``*_ltx2_audio`` file.
    """
    model_type = str(getattr(config.caching, "model_type", "ltx2") or "ltx2").lower()
    if model_type == "minimax_h3":
        return ARCHITECTURE_MINIMAX_H3, True
    return ARCH, False


def _requires_audio(config: ProjectConfig, entry: DatasetEntry) -> bool:
    """Whether this dataset's target cache must contain audio latents."""
    if entry.type == "audio":
        return True
    model_type = str(getattr(config.caching, "model_type", "ltx2") or "ltx2").lower()
    if model_type == "minimax_h3":
        # H3 image caches intentionally contain only the one-frame video VAE
        # latent. Video targets use the default AV target mode and include audio.
        return entry.type == "video"
    mode = str(getattr(config.caching, "ltx2_mode", "video") or "video").lower()
    return entry.type == "video" and mode == "av"


class CacheBucketStatus(BaseModel):
    bucket: str
    count: int
    resolution: str | None = None
    frames: int | None = None
    batch_size: int = 1
    num_batches: int = 0
    tail_items: int = 0
    fill_ratio: float = 1.0
    underfilled: bool = False
    files: list[str] = Field(default_factory=list)
    truncated_files: int = 0
    estimated_tokens_per_clip: int | None = None
    pack_utilization: float | None = None


class CacheDatasetStatus(BaseModel):
    index: int
    group: str
    type: str
    directory: str
    cache_directory: str
    source_count: int = 0
    latent_count: int = 0
    text_count: int = 0
    audio_count: int = 0
    dino_count: int = 0
    missing_latent: int = 0
    missing_text: int = 0
    missing_audio: int = 0
    stale_latent: int = 0
    stale_text: int = 0
    stale_audio: int = 0
    orphan_latent: int = 0
    buckets: list[CacheBucketStatus] = Field(default_factory=list)
    smallest_buckets: list[CacheBucketStatus] = Field(default_factory=list)
    packing_summary: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)


class CacheStatusResponse(BaseModel):
    generated_at: str
    rows: list[CacheDatasetStatus]
    totals: dict[str, int]


def _project_config(request: Request) -> ProjectConfig:
    config = getattr(request.app.state, "project_config", None)
    if config is None:
        raise HTTPException(status_code=400, detail="No project loaded")
    return config


def _media_extensions(dataset_type: str) -> set[str]:
    if dataset_type == "image":
        return {ext.lower() for ext in IMAGE_EXTENSIONS}
    if dataset_type == "audio":
        return {ext.lower() for ext in AUDIO_EXTENSIONS}
    return {ext.lower() for ext in VIDEO_EXTENSIONS}


def _iter_media_files(path: Path, dataset_type: str) -> list[Path]:
    if not path.exists() or not path.is_dir():
        return []
    exts = _media_extensions(dataset_type)
    return sorted(item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in exts)


def _jsonl_source_keys(dataset_type: str) -> tuple[str, ...]:
    return {
        "video": ("video_path", "video", "video_key", "item_key", "path", "file"),
        "image": ("image_path", "image", "image_key", "item_key", "path", "file"),
        "audio": ("audio_path", "audio", "audio_key", "item_key", "path", "file"),
    }.get(dataset_type, ("item_key", "path", "file"))


def _iter_jsonl_sources(path: Path, dataset_type: str) -> list[Path]:
    if not path.exists() or not path.is_file():
        return []
    sources: list[Path] = []
    keys = _jsonl_source_keys(dataset_type)
    try:
        base = path.parent
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                continue
            raw = next((row.get(key) for key in keys if row.get(key)), None)
            if not raw:
                continue
            source = Path(str(raw))
            sources.append(source if source.is_absolute() else base / source)
    except Exception:
        return []
    return sources


def _source_files(entry: DatasetEntry) -> list[Path]:
    jsonl = Path(entry.jsonl_file) if entry.jsonl_file else None
    if jsonl:
        sources = _iter_jsonl_sources(jsonl, entry.type)
        if sources:
            return sources
    directory = Path(entry.directory) if entry.directory else None
    if not directory:
        return []
    return _iter_media_files(directory, entry.type)


def _default_cache_dir(entry: DatasetEntry) -> str:
    if entry.cache_directory:
        return entry.cache_directory
    if entry.directory:
        return str(Path(entry.directory) / "cache")
    if entry.jsonl_file:
        return str(Path(entry.jsonl_file).parent / "cache")
    return ""


def _stem_set(paths: list[Path]) -> set[str]:
    return {path.stem for path in paths}


def _source_key_set(paths: list[Path]) -> set[str]:
    keys: set[str] = set()
    for path in paths:
        keys.add(path.stem)
        keys.add(path.name)
    return keys


def _cache_files(cache_dir: Path, suffix: str) -> list[Path]:
    if not cache_dir.exists() or not cache_dir.is_dir():
        return []
    return sorted(cache_dir.glob(f"*{suffix}"))


def _cache_stems(files: list[Path], suffix: str) -> set[str]:
    stems: set[str] = set()
    dim_re = re.compile(r"_(\d+x\d+)$")
    for path in files:
        name = path.name
        if not name.endswith(suffix):
            continue
        stem = name[: -len(suffix)]
        stems.add(dim_re.sub("", stem))
    return stems


def _matches_source(cache_stem: str, source_keys: set[str]) -> bool:
    if cache_stem in source_keys:
        return True
    return any(cache_stem.startswith(f"{source_key}_") for source_key in source_keys)


def _matched_source_count(cache_stems: set[str], source_keys: set[str]) -> int:
    if not source_keys:
        return len(cache_stems)
    return sum(
        1
        for source_key in source_keys
        if source_key in cache_stems or any(stem.startswith(f"{source_key}_") for stem in cache_stems)
    )


def _resolve_bucket_file_label(
    cache_file: Path,
    latent_suffix: str,
    source_by_stem: dict[str, Path] | None,
) -> str:
    if source_by_stem:
        stem = cache_file.name[: -len(latent_suffix)]
        stem = re.sub(r"_(\d+x\d+)$", "", stem)
        source = source_by_stem.get(stem)
        if source is None:
            stem_no_window = re.sub(r"_\d+-\d+(?:-\d+)?$", "", stem)
            source = source_by_stem.get(stem_no_window)
        if source is None:
            source = next((path for key, path in source_by_stem.items() if stem.startswith(f"{key}_")), None)
        if source is not None:
            return str(source)
    return str(cache_file)


def _bucket_counts(
    latent_files: list[Path],
    architecture: str,
    *,
    batch_size: int = 1,
    pack_clips: bool = False,
    pack_tokens: int | None = None,
    max_files_per_bucket: int = 20,
    source_by_stem: dict[str, Path] | None = None,
) -> tuple[list[CacheBucketStatus], list[CacheBucketStatus], dict[str, Any] | None]:
    batch_size = max(1, int(batch_size or 1))
    latent_suffix = f"_{architecture}.safetensors"
    video_pattern = re.compile(rf"_\d+-(\d+)(?:-\d+)?_(\d+)x(\d+)_{re.escape(architecture)}\.safetensors$")
    image_pattern = re.compile(rf"_(\d+)x(\d+)_{re.escape(architecture)}\.safetensors$")

    grouped: dict[tuple[str, str | None, int | None, tuple[int, ...] | None], list[str]] = {}
    for path in latent_files:
        video_match = video_pattern.search(path.name)
        if video_match:
            frames = int(video_match.group(1))
            width = int(video_match.group(2))
            height = int(video_match.group(3))
            resolution = f"{width}x{height}"
            label = f"{resolution}x{frames}f"
            key = (label, resolution, frames, (width, height, frames))
        else:
            image_match = image_pattern.search(path.name)
            if image_match:
                width = int(image_match.group(1))
                height = int(image_match.group(2))
                resolution = f"{width}x{height}"
                key = (resolution, resolution, None, (width, height))
            else:
                key = ("unknown", None, None, None)
        grouped.setdefault(key, []).append(_resolve_bucket_file_label(path, latent_suffix, source_by_stem))

    buckets: list[CacheBucketStatus] = []
    total_tokens = 0
    total_pack_capacity = 0
    unpaired_tail_clips = 0
    overflow_clips = 0
    max_clip_tokens: int | None = None
    most_expensive_bucket: str | None = None
    most_expensive_files: list[str] = []

    for (label, resolution, frames, reso_tuple), raw_files in sorted(grouped.items(), key=lambda pair: pair[0][0]):
        count = len(raw_files)
        num_batches = math.ceil(count / batch_size) if count > 0 else 0
        tail_items = count % batch_size
        capacity = num_batches * batch_size
        fill_ratio = round(count / capacity, 4) if capacity > 0 else 1.0
        underfilled = (tail_items > 0) or (0 < count < batch_size)
        unique_files = sorted(set(raw_files))
        shown_files = unique_files[: max(0, max_files_per_bucket)]
        truncated_files = max(0, len(unique_files) - len(shown_files))

        est_tokens: int | None = None
        pack_utilization: float | None = None
        if architecture == ARCHITECTURE_MINIMAX_H3 and reso_tuple is not None:
            est_tokens = estimate_h3_bucket_tokens(reso_tuple)
        if est_tokens is not None:
            bucket_tokens = est_tokens * count
            total_tokens += bucket_tokens
            if max_clip_tokens is None or est_tokens > max_clip_tokens:
                max_clip_tokens = est_tokens
                most_expensive_bucket = label
                most_expensive_files = shown_files[:5]
            if batch_size > 1 and tail_items == 1:
                unpaired_tail_clips += 1
            if pack_tokens is not None and pack_tokens > 0 and num_batches > 0:
                bucket_pack_cap = num_batches * pack_tokens
                total_pack_capacity += bucket_pack_cap
                pack_utilization = round(bucket_tokens / bucket_pack_cap, 4)
                if est_tokens > pack_tokens:
                    overflow_clips += count

        buckets.append(
            CacheBucketStatus(
                bucket=label,
                count=count,
                resolution=resolution,
                frames=frames,
                batch_size=batch_size,
                num_batches=num_batches,
                tail_items=tail_items,
                fill_ratio=fill_ratio,
                underfilled=underfilled,
                files=shown_files,
                truncated_files=truncated_files,
                estimated_tokens_per_clip=est_tokens,
                pack_utilization=pack_utilization,
            )
        )

    smallest = sorted(buckets, key=lambda item: (item.count, item.fill_ratio, item.bucket))[:10]

    packing_summary: dict[str, Any] | None = None
    if buckets and (pack_clips or (pack_tokens is not None and pack_tokens > 0) or max_clip_tokens is not None):
        total_items = sum(item.count for item in buckets)
        total_batches = sum(item.num_batches for item in buckets)
        total_capacity = total_batches * batch_size
        packing_summary = {
            "unique_shapes": len(buckets),
            "total_items": total_items,
            "total_batches": total_batches,
            "underfilled_buckets": sum(1 for item in buckets if item.underfilled),
            "overall_fill_ratio": round(total_items / total_capacity, 4) if total_capacity > 0 else 1.0,
            "unpaired_tail_clips": unpaired_tail_clips,
        }
        if max_clip_tokens is not None:
            packing_summary["total_tokens"] = total_tokens
            packing_summary["max_clip_tokens"] = max_clip_tokens
            packing_summary["most_expensive_bucket"] = most_expensive_bucket
            packing_summary["most_expensive_files"] = most_expensive_files
        if pack_tokens is not None and pack_tokens > 0:
            packing_summary["pack_tokens"] = pack_tokens
            packing_summary["overall_pack_utilization"] = (
                round(total_tokens / total_pack_capacity, 4) if total_pack_capacity > 0 else 0.0
            )
            packing_summary["overflow_clips"] = overflow_clips

    return buckets, smallest, packing_summary


def _stale_count(cache_files: list[Path], source_by_stem: dict[str, Path], suffix: str) -> int:
    stale = 0
    dim_re = re.compile(r"_(\d+x\d+)$")
    for cache_file in cache_files:
        stem = cache_file.name[: -len(suffix)]
        stem = dim_re.sub("", stem)
        source = source_by_stem.get(stem)
        if source is None:
            source = next((path for key, path in source_by_stem.items() if stem.startswith(f"{key}_")), None)
        if source is None:
            continue
        try:
            if cache_file.stat().st_mtime < source.stat().st_mtime:
                stale += 1
        except OSError:
            continue
    return stale


def _scan_entry(
    entry: DatasetEntry,
    *,
    index: int,
    group: str,
    require_audio: bool,
    architecture: str = ARCH,
    audio_embedded: bool = False,
    pack_clips: bool = False,
    pack_tokens: int | None = None,
) -> CacheDatasetStatus:
    cache_dir_text = _default_cache_dir(entry)
    row = CacheDatasetStatus(
        index=index, group=group, type=entry.type, directory=entry.directory or entry.jsonl_file, cache_directory=cache_dir_text
    )

    sources = _source_files(entry)
    source_stems = _stem_set(sources)
    source_keys = _source_key_set(sources)
    source_by_stem = {key: path for path in sources for key in (path.stem, path.name)}
    row.source_count = len(source_stems)

    if not row.directory:
        row.warnings.append("No source path configured")
    elif not sources:
        row.warnings.append("No source media found")

    cache_dir = Path(cache_dir_text) if cache_dir_text else None
    if cache_dir is None or not cache_dir_text:
        row.warnings.append("No cache directory configured")
        return row
    if not cache_dir.exists():
        row.warnings.append("Cache directory not found")
        row.missing_latent = row.source_count
        row.missing_text = row.source_count
        if require_audio:
            row.missing_audio = row.source_count
        return row

    latent_suffix = f"_{architecture}.safetensors"
    text_suffix = f"_{architecture}_te.safetensors"
    audio_suffix = f"_{architecture}_audio.safetensors"
    dino_suffix = f"_{architecture}_dino.safetensors"
    latent_files = _cache_files(cache_dir, latent_suffix)
    text_files = _cache_files(cache_dir, text_suffix)
    audio_files = _cache_files(cache_dir, audio_suffix)
    dino_files = _cache_files(cache_dir, dino_suffix)

    latent_stems = _cache_stems(latent_files, latent_suffix)
    text_stems = _cache_stems(text_files, text_suffix)
    audio_stems = _cache_stems(audio_files, audio_suffix)

    row.latent_count = _matched_source_count(latent_stems, source_keys)
    row.text_count = _matched_source_count(text_stems, source_keys)
    row.audio_count = row.latent_count if audio_embedded and require_audio else _matched_source_count(audio_stems, source_keys)
    row.dino_count = len(dino_files)

    row.missing_latent = max(row.source_count - row.latent_count, 0)
    row.missing_text = max(row.source_count - row.text_count, 0)
    if require_audio:
        row.missing_audio = max(row.source_count - row.audio_count, 0)

    row.stale_latent = _stale_count(latent_files, source_by_stem, latent_suffix)
    row.stale_text = _stale_count(text_files, source_by_stem, text_suffix)
    row.stale_audio = _stale_count(audio_files, source_by_stem, audio_suffix)
    row.orphan_latent = sum(1 for stem in latent_stems if not _matches_source(stem, source_keys)) if source_keys else 0
    row.buckets, row.smallest_buckets, row.packing_summary = _bucket_counts(
        latent_files,
        architecture,
        batch_size=max(1, int(getattr(entry, "batch_size", None) or 1)),
        pack_clips=pack_clips,
        pack_tokens=pack_tokens,
        source_by_stem=source_by_stem,
    )
    return row


def _h3_pack_settings(config: ProjectConfig) -> tuple[bool, int | None]:
    h3_fft = getattr(config, "h3_full_finetune", None)
    if h3_fft is not None and getattr(h3_fft, "h3_pack_clips", False):
        tokens = getattr(h3_fft, "h3_pack_tokens", None)
        return True, int(tokens) if tokens else None
    return False, None


@router.get("/status", response_model=CacheStatusResponse)
async def cache_status(request: Request):
    config = _project_config(request)
    architecture, audio_embedded = _cache_layout(config)
    pack_clips, pack_tokens = _h3_pack_settings(config)
    rows: list[CacheDatasetStatus] = []
    for index, entry in enumerate(config.dataset.datasets):
        rows.append(
            _scan_entry(
                entry,
                index=index,
                group="train",
                require_audio=_requires_audio(config, entry),
                architecture=architecture,
                audio_embedded=audio_embedded,
                pack_clips=pack_clips,
                pack_tokens=pack_tokens,
            )
        )
    for index, entry in enumerate(config.dataset.validation_datasets):
        rows.append(
            _scan_entry(
                entry,
                index=index,
                group="validation",
                require_audio=_requires_audio(config, entry),
                architecture=architecture,
                audio_embedded=audio_embedded,
                pack_clips=pack_clips,
                pack_tokens=pack_tokens,
            )
        )

    total_keys = (
        "source_count",
        "latent_count",
        "text_count",
        "audio_count",
        "dino_count",
        "missing_latent",
        "missing_text",
        "missing_audio",
        "stale_latent",
        "stale_text",
        "stale_audio",
        "orphan_latent",
    )
    totals = {key: sum(int(getattr(row, key)) for row in rows) for key in total_keys}
    return CacheStatusResponse(generated_at=datetime.now().isoformat(timespec="seconds"), rows=rows, totals=totals)
