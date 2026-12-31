"""Ref2VA media preparation for MiniMax H3's released reference path."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from musubi_tuner.dataset.vfr_utils import (
    analyze_pts_timing,
    demux_clip_timing,
    effective_pts_fps,
    format_vfr_warning,
    frame_duration_seconds,
    frame_timestamp_seconds,
    resample_indices_by_pts,
    stream_end_seconds,
    stream_rates,
)

logger = logging.getLogger(__name__)

from musubi_tuner.minimax_h3.options import (
    REFERENCE_IMAGE_SHORT_EDGE as REFERENCE_IMAGE_SHORT_EDGE,
    REFERENCE_IMAGE_SIZE_MODES as REFERENCE_IMAGE_SIZE_MODES,
    REFERENCE_VIDEO_SHORT_EDGE as REFERENCE_VIDEO_SHORT_EDGE,
    REFERENCE_VIDEO_MAX_PIXELS as REFERENCE_VIDEO_MAX_PIXELS,
    REFERENCE_VIDEO_FPS as REFERENCE_VIDEO_FPS,
    validate_reference_image_short_edge as validate_reference_image_short_edge,
    validate_reference_image_sizing as validate_reference_image_sizing,
    validate_reference_video_fps as validate_reference_video_fps,
)
from musubi_tuner.minimax_h3.architecture import AUDIO_SAMPLE_RATE, CANVAS_MULTIPLE, VIDEO_FPS, temporal_shape
from musubi_tuner.minimax_h3.audio import load_audio_asset
from musubi_tuner.minimax_h3.image_training import file_identity
from musubi_tuner.minimax_h3.media import (
    AudioProcessingSpec,
    CropMode,
    MediaAsset,
    MediaModality,
    MissingMediaPolicy,
    PadMode,
)

REFERENCE_FINGERPRINT_KEY = "reference_fingerprint"

REFERENCE_IMAGE_SIZE_MODE = "short_edge"
REFERENCE_VIDEO_SAMPLE_FPS = 2
REFERENCE_VIDEO_TEMPORAL_PATCH = 2
MAX_REFERENCE_IMAGES = 9
MAX_REFERENCE_VIDEOS = 3
MAX_REFERENCE_AUDIOS = 3
MAX_REFERENCES = 12


class H3ReferenceKind(IntEnum):
    IMAGE = 0
    VIDEO = 1
    AUDIO = 2


@dataclass
class H3PreparedReference:
    kind: H3ReferenceKind
    image: Image.Image | None = None
    frames: np.ndarray | None = None
    waveform: torch.Tensor | None = None
    block_timestamps: tuple[float, ...] = ()
    # Rate of ``frames`` in source seconds. The truncation path resamples to the
    # released 24 fps grid; temporal subsampling instead keeps its own rate, and
    # the Qwen presentation needs it to label the frames with real source times.
    sample_fps: float = float(VIDEO_FPS)
    aligned_to_target: bool = False
    source_fps: float | None = None

    @property
    def has_audio(self) -> bool:
        return self.waveform is not None


def _kind(asset: MediaAsset) -> H3ReferenceKind:
    return {
        MediaModality.IMAGE: H3ReferenceKind.IMAGE,
        MediaModality.VIDEO: H3ReferenceKind.VIDEO,
        MediaModality.AUDIO: H3ReferenceKind.AUDIO,
    }[asset.modality]


def reference_assets(item: Any) -> tuple[MediaAsset, ...]:
    assets = tuple(asset for asset in getattr(item, "h3_media_assets", ()) if asset.role == "reference")
    counts = {
        kind: sum(asset.modality is modality for asset in assets)
        for kind, modality in (
            (H3ReferenceKind.IMAGE, MediaModality.IMAGE),
            (H3ReferenceKind.VIDEO, MediaModality.VIDEO),
            (H3ReferenceKind.AUDIO, MediaModality.AUDIO),
        )
    }
    limits = {
        H3ReferenceKind.IMAGE: MAX_REFERENCE_IMAGES,
        H3ReferenceKind.VIDEO: MAX_REFERENCE_VIDEOS,
        H3ReferenceKind.AUDIO: MAX_REFERENCE_AUDIOS,
    }
    for kind, count in counts.items():
        if count > limits[kind]:
            raise ValueError(f"MiniMax H3 accepts at most {limits[kind]} {kind.name.lower()} references, got {count}")
    if len(assets) > MAX_REFERENCES:
        raise ValueError(f"MiniMax H3 accepts at most {MAX_REFERENCES} references, got {len(assets)}")
    # An audio-only reference set is legal for TRAINING. The released inference
    # contract still requires a visual reference (request.py keeps that guard),
    # so a run built this way is off-distribution by construction; the packer,
    # the Qwen presentation and the cache all handle kind=2-only sets natively.
    return assets


def reference_fingerprint(assets: Sequence[MediaAsset]) -> str | None:
    references = [asset for asset in assets if asset.role == "reference"]
    if not references:
        return None
    entries: list[dict[str, Any]] = []
    for order, asset in enumerate(references):
        entry = {"order": order, "kind": int(_kind(asset)), **file_identity(asset.path)}
        if asset.modality is MediaModality.VIDEO:
            entry["include_audio"] = bool(asset.metadata.get("include_audio", True))
        if asset.metadata.get("aligned_to_target", False):
            # Omit false so ordinary-reference fingerprints remain byte-for-byte
            # compatible with caches created before aligned guides existed.
            entry["aligned_to_target"] = True
        audio_path = asset.metadata.get("audio_path")
        if audio_path:
            entry["audio"] = file_identity(Path(audio_path))
        entries.append(entry)
    descriptor = {"format": 1, "references": entries}
    encoded = json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _round_to_multiple(value: float) -> int:
    # Explicit half-up: ``round`` is banker's, so a dimension landing exactly on
    # a half-multiple would alternate between the two neighbours by parity.
    return max(CANVAS_MULTIPLE, math.floor(value / CANVAS_MULTIPLE + 0.5) * CANVAS_MULTIPLE)


def _multiple_size(width: float, height: float, max_pixels: int | None = None) -> tuple[int, int]:
    """Return ``(height, width)`` snapped to the canvas multiple.

    Rounding happens first so the result is always canvas-aligned. When
    ``max_pixels`` is given the aligned dimensions are then stepped down, one
    canvas multiple at a time off the longer edge, until the area fits: clamping
    before rounding lets the rounding push the area back over the cap, which for
    extreme aspect ratios overshot it severalfold.

    Both edges are floored at ``CANVAS_MULTIPLE``. A cap below
    ``CANVAS_MULTIPLE**2`` (rejected by the validators) therefore cannot be
    satisfied and the single degenerate ``CANVAS_MULTIPLE x CANVAS_MULTIPLE``
    result is returned instead.
    """
    resolved_height = _round_to_multiple(height)
    resolved_width = _round_to_multiple(width)
    if max_pixels is not None:
        while resolved_height * resolved_width > max_pixels and (
            resolved_height > CANVAS_MULTIPLE or resolved_width > CANVAS_MULTIPLE
        ):
            if resolved_height >= resolved_width and resolved_height > CANVAS_MULTIPLE:
                resolved_height -= CANVAS_MULTIPLE
            else:
                resolved_width -= CANVAS_MULTIPLE
    return resolved_height, resolved_width


def resolve_reference_image_size(width: int, height: int, short_edge: int = REFERENCE_IMAGE_SHORT_EDGE) -> tuple[int, int]:
    if width <= 0 or height <= 0 or width > 4 * height or height > 4 * width:
        raise ValueError(f"H3 reference image must have a positive 1:4 to 4:1 aspect ratio, got {width}x{height}")
    validate_reference_image_short_edge(short_edge)
    scale = short_edge / min(width, height)
    return _multiple_size(width * scale, height * scale)


def resolve_reference_image_area_size(width: int, height: int, target_pixels: int) -> tuple[int, int]:
    if width <= 0 or height <= 0 or width > 4 * height or height > 4 * width:
        raise ValueError(f"H3 reference image must have a positive 1:4 to 4:1 aspect ratio, got {width}x{height}")
    if target_pixels < CANVAS_MULTIPLE**2:
        raise ValueError(f"H3 reference image target area must be at least {CANVAS_MULTIPLE**2} pixels")
    scale = math.sqrt(target_pixels / (width * height))
    return _multiple_size(width * scale, height * scale)


def validate_reference_video_sizing(short_edge: int, max_pixels: int) -> tuple[int, int]:
    if short_edge < CANVAS_MULTIPLE:
        raise ValueError(f"H3 reference video short edge must be at least {CANVAS_MULTIPLE}, got {short_edge}")
    if max_pixels < CANVAS_MULTIPLE**2:
        raise ValueError(f"H3 reference video max pixels must be at least {CANVAS_MULTIPLE**2}, got {max_pixels}")
    return short_edge, max_pixels


def reference_video_rope_stride(sample_fps: float, source_fps: float | None) -> float:
    """Convert a sampled frame cadence to released 24-fps RoPE frame units."""
    sample_fps = validate_reference_video_fps(sample_fps)
    if not sample_fps:
        raise ValueError("H3 reference-video stride RoPE requires a positive --reference_video_fps")
    if source_fps is None or not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("H3 reference-video stride RoPE requires source fps metadata; re-cache reference latents")
    # The decoder skips duplicate source indices, so a requested rate above the
    # source rate produces each source frame exactly once.
    return VIDEO_FPS / min(sample_fps, source_fps)


def resolve_reference_video_size(
    width: int,
    height: int,
    short_edge: int = REFERENCE_VIDEO_SHORT_EDGE,
    max_pixels: int = REFERENCE_VIDEO_MAX_PIXELS,
) -> tuple[int, int]:
    if width <= 0 or height <= 0 or width > 4 * height or height > 4 * width:
        raise ValueError(f"H3 reference video must have a positive 1:4 to 4:1 aspect ratio, got {width}x{height}")
    validate_reference_video_sizing(short_edge, max_pixels)
    ratio = width / height
    if ratio >= 1:
        resolved_width, resolved_height = short_edge * ratio, float(short_edge)
    else:
        resolved_width, resolved_height = float(short_edge), short_edge / ratio
    area = resolved_width * resolved_height
    if area > max_pixels:
        scale = math.sqrt(max_pixels / area)
        resolved_width *= scale
        resolved_height *= scale
    return _multiple_size(resolved_width, resolved_height, max_pixels)


def _source_frame_limit(target_frames: int, source_fps: float) -> int:
    if target_frames <= 0 or source_fps <= 0:
        raise ValueError("H3 reference frame limits require positive frame counts and frame rates")
    return max(1, math.ceil((target_frames - 0.5) / (VIDEO_FPS / source_fps)))


def _reference_subsample_indices(source_fps: float, sample_fps: float) -> Iterator[int]:
    if source_fps <= 0 or sample_fps <= 0:
        raise ValueError("H3 reference video subsampling requires positive source and sample frame rates")
    stride = source_fps / sample_fps
    step = 0
    previous = -1
    while True:
        index = math.floor(step * stride + 0.5)
        if index > previous:
            yield index
            previous = index
        step += 1


def _scan_video_timestamps(
    path: Path,
    *,
    max_duration_s: float | None = None,
) -> tuple[list[float | None], float | None, float | None, float | None, float | None, float | None]:
    import av

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"H3 reference video has no video stream: {path}")
        stream = container.streams.video[0]
        avg_fps, r_fps, guessed_fps, tb = stream_rates(stream)
        timestamps: list[float | None] = []
        last_dur: float | None = None
        last_ts: float | None = None
        t0: float | None = None
        truncated = False
        for frame in container.decode(stream):
            ts = frame_timestamp_seconds(frame, tb)
            timestamps.append(ts)
            # Always record the actual final frame's duration/timestamp (never reuse prior frames).
            last_dur = frame_duration_seconds(frame, tb)
            last_ts = ts
            if ts is not None:
                if t0 is None:
                    t0 = ts
                elif max_duration_s is not None and len(timestamps) >= 3 and (ts - t0) > max_duration_s:
                    truncated = True
                    break
        if last_dur is None and not truncated and last_ts is not None:
            end_s = stream_end_seconds(stream, tb)
            if end_s is not None and end_s > last_ts:
                last_dur = end_s - last_ts
    return timestamps, avg_fps, r_fps, guessed_fps, tb, last_dur


def _materialize_video_indices(path: Path, selected_indices: Sequence[int]) -> np.ndarray:
    import av

    needed = set(selected_indices)
    max_needed = max(needed)
    decoded_by_idx: dict[int, np.ndarray] = {}
    decoded_count = 0
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"H3 reference video has no video stream: {path}")
        stream = container.streams.video[0]
        for frame_index, frame in enumerate(container.decode(stream)):
            decoded_count = frame_index + 1
            if frame_index in needed:
                decoded_by_idx[frame_index] = frame.to_ndarray(format="rgb24")
            if frame_index >= max_needed:
                break
    missing = needed - set(decoded_by_idx.keys())
    if missing:
        raise ValueError(
            f"Requested frame indices {sorted(missing)[:5]} could not be decoded from H3 reference video {path} "
            f"(decoded {decoded_count} frames)"
        )
    frames = [decoded_by_idx[idx] for idx in selected_indices]
    if not frames:
        raise ValueError(f"H3 reference video produced no frames: {path}")
    return np.stack(frames)


def _decode_video_cfr(
    path: Path,
    target_frames: int | None,
    *,
    sample_fps: float | None,
    source_fps: float,
) -> tuple[list[np.ndarray], list[float | None], float | None, float | None, float | None, float | None, float | None]:
    import av

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"H3 reference video has no video stream: {path}")
        stream = container.streams.video[0]
        avg_fps, r_fps, guessed_fps, tb = stream_rates(stream)
        source_limit = _source_frame_limit(target_frames, source_fps) if target_frames is not None else None
        frames: list[np.ndarray] = []
        timestamps: list[float | None] = []
        last_dur: float | None = None
        last_ts: float | None = None
        truncated = False
        indices = _reference_subsample_indices(source_fps, sample_fps) if sample_fps is not None else None
        next_index = next(indices) if indices is not None else None
        for frame_index, frame in enumerate(container.decode(stream)):
            ts = frame_timestamp_seconds(frame, tb)
            timestamps.append(ts)
            last_dur = frame_duration_seconds(frame, tb)
            last_ts = ts
            if indices is None or frame_index == next_index:
                frames.append(frame.to_ndarray(format="rgb24"))
                if indices is not None:
                    next_index = next(indices)
            if source_limit is not None and frame_index + 1 >= source_limit:
                truncated = True
                break
        if last_dur is None and not truncated and last_ts is not None:
            end_s = stream_end_seconds(stream, tb)
            if end_s is not None and end_s > last_ts:
                last_dur = end_s - last_ts
    return frames, timestamps, avg_fps, r_fps, guessed_fps, tb, last_dur


def _decode_video_vfr(
    path: Path,
    timestamps: Sequence[float | None],
    timing: Any,
    target_frames: int | None,
    *,
    sample_fps: float | None,
    source_fps: float,
    last_frame_duration_s: float | None = None,
) -> tuple[np.ndarray, float]:
    if sample_fps is not None:
        eff_fps = effective_pts_fps(timestamps, fallback_fps=source_fps)
        # Keep uniform temporal spacing via causal hold (never deduplicate across stalls)
        # so downstream fixed-stride RoPE (VIDEO_FPS / min(sample_fps, eff_fps)) matches
        # the exact frame grid.
        grid_fps = min(sample_fps, eff_fps)
        max_samples: int | None = None
        if target_frames is not None:
            max_samples = max(1, math.floor((float(target_frames) / float(VIDEO_FPS)) * grid_fps + 0.5))
        selected = resample_indices_by_pts(
            timestamps,
            grid_fps,
            fallback_fps=eff_fps,
            max_output_frames=max_samples,
            deduplicate=False,
            last_frame_duration_s=last_frame_duration_s,
        )
        logger.warning(
            format_vfr_warning(
                path,
                timing,
                action=f"sampling reference frames by PTS at {grid_fps:.3f} fps (eff_fps={eff_fps:.3f})",
            )
        )
        return _materialize_video_indices(path, selected), eff_fps

    selected = resample_indices_by_pts(
        timestamps,
        float(VIDEO_FPS),
        fallback_fps=source_fps,
        max_output_frames=target_frames,
        last_frame_duration_s=last_frame_duration_s,
    )
    logger.warning(
        format_vfr_warning(
            path,
            timing,
            action=f"normalizing reference frames by PTS to {VIDEO_FPS} fps CFR",
        )
    )
    return _materialize_video_indices(path, selected), float(VIDEO_FPS)


def _decode_video(path: Path, target_frames: int | None = None, *, sample_fps: float | None = None) -> tuple[np.ndarray, float]:
    try:
        # Fast demux-only clip-level check flags clips needing full decoded PTS verification
        # (late VFR transitions, header disagreement, missing packet PTS, or DTS anomalies).
        clip_timing = demux_clip_timing(path)
        source_fps = clip_timing.avg_fps or clip_timing.guessed_fps or clip_timing.r_fps or clip_timing.fitted_fps
        needs_full_scan = (
            clip_timing.is_vfr or clip_timing.header_vfr or clip_timing.needs_decoded_verification or source_fps is None
        )

        if needs_full_scan:
            timestamps, avg_fps, r_fps, guessed_fps, tb, last_dur = _scan_video_timestamps(path)
            if not timestamps:
                raise ValueError(f"H3 reference video produced no frames: {path}")
            timing = analyze_pts_timing(
                timestamps,
                avg_fps=avg_fps,
                r_fps=r_fps,
                guessed_fps=guessed_fps,
                time_base=tb,
                nominal_fps=source_fps,
            )
            resolved_fps = source_fps or timing.effective_fps
            if resolved_fps is None or resolved_fps <= 0:
                raise ValueError(f"H3 reference video has no usable frame rate: {path}")
            if timing.is_vfr and any(ts is not None for ts in timestamps):
                return _decode_video_vfr(
                    path,
                    timestamps,
                    timing,
                    target_frames,
                    sample_fps=sample_fps,
                    source_fps=resolved_fps,
                    last_frame_duration_s=last_dur,
                )
            frames, _, _, _, _, _, _ = _decode_video_cfr(path, target_frames, sample_fps=sample_fps, source_fps=resolved_fps)
            if not frames:
                raise ValueError(f"H3 reference video produced no frames: {path}")
            return np.stack(frames), resolved_fps

        if source_fps is None or source_fps <= 0:
            raise ValueError(f"H3 reference video has no usable frame rate: {path}")

        frames, timestamps, avg_fps, r_fps, guessed_fps, tb, last_dur = _decode_video_cfr(
            path, target_frames, sample_fps=sample_fps, source_fps=source_fps
        )
        if not frames:
            raise ValueError(f"H3 reference video produced no frames: {path}")

        timing = analyze_pts_timing(
            timestamps,
            avg_fps=avg_fps,
            r_fps=r_fps,
            guessed_fps=guessed_fps,
            time_base=tb,
            nominal_fps=source_fps,
        )
        if timing.is_vfr and any(ts is not None for ts in timestamps):
            if sample_fps is None and target_frames is not None:
                max_dur = (target_frames + 1) / float(VIDEO_FPS)
                timestamps, avg_fps, r_fps, guessed_fps, tb, last_dur = _scan_video_timestamps(path, max_duration_s=max_dur)
                timing = analyze_pts_timing(
                    timestamps,
                    avg_fps=avg_fps,
                    r_fps=r_fps,
                    guessed_fps=guessed_fps,
                    time_base=tb,
                    nominal_fps=source_fps,
                )
            return _decode_video_vfr(
                path,
                timestamps,
                timing,
                target_frames,
                sample_fps=sample_fps,
                source_fps=source_fps,
                last_frame_duration_s=last_dur,
            )
    except ValueError:
        raise
    except Exception as error:
        raise RuntimeError(f"cannot decode H3 reference video {path}: {error}") from error
    return np.stack(frames), source_fps


def resample_reference_frames(frames: np.ndarray, source_fps: float) -> np.ndarray:
    if source_fps <= 0:
        raise ValueError("H3 reference video frame rate must be positive")
    if math.isclose(source_fps, VIDEO_FPS):
        return frames
    scale = VIDEO_FPS / source_fps
    slots = np.floor(np.arange(frames.shape[0]) * scale + 0.5).astype(np.int64)
    repeats = np.diff(slots, append=math.floor(frames.shape[0] * scale + 0.5))
    return np.repeat(frames, repeats, axis=0)


def subsample_reference_frames(frames: np.ndarray, source_fps: float, sample_fps: float) -> np.ndarray:
    """Take ``sample_fps`` frames per source second across the WHOLE reference clip.

    The grid is deterministic: sample ``k`` is source frame
    ``floor(k * source_fps / sample_fps + 0.5)`` -- round-half-up, no RNG -- and
    sampling stops at the end of the clip. A rate at or above the source rate
    degenerates to every frame exactly once, because a repeated index is dropped
    rather than duplicated.
    """
    indices: list[int] = []
    for index in _reference_subsample_indices(source_fps, sample_fps):
        if index >= frames.shape[0]:
            break
        indices.append(index)
    if not indices:
        raise ValueError("H3 reference video subsampling produced no frames")
    return frames[indices]


def land_reference_frame_count(count: int, target_frames: int) -> int:
    """Snap a subsampled length onto the packer's legal grid within the target budget.

    Legal reference lengths are one frame or ``17n + 5``; the ceiling is the same
    one the truncation path enforces -- the largest legal count that still fits
    the target's frame budget. Below that ceiling the nearest legal count wins,
    ties padding upwards, so a subsampled span is completed rather than cut back
    to a much shorter legal length.
    """
    if count < 1:
        raise ValueError(f"H3 reference video must provide at least one subsampled frame, got {count}")
    budget = trim_reference_frames(target_frames)
    if count >= budget:
        return budget
    lower = trim_reference_frames(count)
    upper = 5 if lower == 1 else lower + 17
    if upper > budget:
        return lower
    return upper if upper - count <= count - lower else lower


def _prepare_image(asset: MediaAsset, short_edge: int, size_mode: str, target_pixels: int) -> Image.Image:
    with Image.open(asset.path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if size_mode == "target_area":
            height, width = resolve_reference_image_area_size(*image.size, target_pixels)
        else:
            height, width = resolve_reference_image_size(*image.size, short_edge)
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        return image.copy()


def _prepare_video(
    asset: MediaAsset,
    target_frames: int,
    short_edge: int,
    max_pixels: int,
    sample_fps: float = REFERENCE_VIDEO_FPS,
    aligned_size: tuple[int, int] | None = None,
    *,
    with_source_fps: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    if aligned_size is not None:
        frames, source_fps = _decode_video(asset.path)
        frames = resample_reference_frames(frames, source_fps)
        if frames.shape[0] < target_frames:
            frames = np.concatenate((frames, np.repeat(frames[-1:], target_frames - frames.shape[0], axis=0)))
        frames = frames[:target_frames]
        height, width = aligned_size
        if frames.shape[1:3] != (height, width):
            frames = np.stack(
                [np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.LANCZOS)) for frame in frames]
            )
        return (frames, source_fps) if with_source_fps else frames
    if validate_reference_video_fps(sample_fps):
        # Subsampling conditions on the whole clip, so the decode cannot stop at
        # the target's worth of source frames the way the truncation path does.
        frames, source_fps = _decode_video(asset.path, sample_fps=sample_fps)
        count = land_reference_frame_count(frames.shape[0], target_frames)
        if frames.shape[0] > count:
            frames = frames[:count]
        elif frames.shape[0] < count:
            frames = np.concatenate((frames, np.repeat(frames[-1:], count - frames.shape[0], axis=0)))
    else:
        frames, source_fps = _decode_video(asset.path, target_frames)
        frames = resample_reference_frames(frames, source_fps)
        frames = frames[:target_frames]
    height, width = resolve_reference_video_size(frames.shape[2], frames.shape[1], short_edge, max_pixels)
    if frames.shape[1:3] != (height, width):
        frames = np.stack(
            [np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.LANCZOS)) for frame in frames]
        )
    return (frames, source_fps) if with_source_fps else frames


def _prepare_audio(asset: MediaAsset, target_frames: int) -> torch.Tensor | None:
    # The canonical grid, not frames / 24 * 32000: the latter overshoots by one audio latent row on
    # frame counts 5, 56, 107, ... and would disagree with temporal_shape() everywhere else.
    samples = temporal_shape(target_frames, align=True).audio_samples
    clip = load_audio_asset(
        asset,
        AudioProcessingSpec(
            sample_rate=AUDIO_SAMPLE_RATE,
            channels=2,
            clip_duration_seconds=samples / AUDIO_SAMPLE_RATE,
            crop_mode=CropMode.BEGINNING,
            # A short reference track is zero-padded to the canonical span, matching the target path.
            # Reference rows carry no valid mask in the packed layout, so the padding is invisible to
            # the model: keep reference audio at least as long as the reference video span.
            pad_mode=PadMode.ZERO,
            missing=MissingMediaPolicy.DROP,
        ),
    )
    if clip is None:
        return None
    return clip.waveform.contiguous()


def _reference_audio_asset(asset: MediaAsset) -> MediaAsset:
    audio_path = asset.metadata.get("audio_path")
    if not audio_path:
        return asset
    return MediaAsset(
        Path(audio_path),
        MediaModality.AUDIO,
        asset.role,
        start_seconds=asset.start_seconds,
        duration_seconds=asset.duration_seconds,
    )


def sample_reference_video_frames(
    frames: np.ndarray,
    frames_fps: float = float(VIDEO_FPS),
) -> tuple[list[np.ndarray], tuple[float, ...]]:
    """Present the prepared frames to Qwen at 2 fps, labelled with source time.

    ``frames_fps`` is the rate the prepared frames already carry: the released
    24 fps grid, or the opt-in subsampling rate. Timestamps come from the chosen
    source frame rather than its position, so a clip already below 2 fps keeps
    every frame and is still labelled with the seconds it actually spans.

    A single presented frame is duplicated: Qwen3-VL's video processor sizes the
    clip before it pads the tail to ``temporal_patch_size``, so a one-frame stack
    trips its ``num_frames < temporal_factor`` guard. The duplicate is exactly
    what the processor would have appended, and only the presentation sees it --
    the VAE path accepts a single reference frame unchanged.
    """
    if frames_fps <= 0:
        raise ValueError("H3 reference video presentation requires a positive frame rate")
    stride = frames_fps / REFERENCE_VIDEO_SAMPLE_FPS
    indices: list[int] = []
    cursor = 0.0
    # Explicit half-up, like every other frame grid in this module: ``round`` is
    # banker's, so a stride landing exactly between two frames would alternate
    # between them by parity.
    while math.floor(cursor + 0.5) < frames.shape[0]:
        index = math.floor(cursor + 0.5)
        if not indices or index > indices[-1]:
            indices.append(index)
        cursor += stride
    if len(indices) == 1:
        indices.append(indices[-1])
    timestamps = [index / frames_fps for index in indices]
    timestamps += [timestamps[-1]] * (-len(timestamps) % REFERENCE_VIDEO_TEMPORAL_PATCH)
    blocks = tuple(
        (timestamps[index] + timestamps[index + REFERENCE_VIDEO_TEMPORAL_PATCH - 1]) / 2
        for index in range(0, len(timestamps), REFERENCE_VIDEO_TEMPORAL_PATCH)
    )
    return [frames[index] for index in indices], blocks


def trim_reference_frames(frame_count: int) -> int:
    if frame_count < 1:
        raise ValueError(f"H3 reference video must provide at least one prepared frame, got {frame_count}")
    if frame_count < 5:
        return 1
    return (frame_count - 5) // 17 * 17 + 5


def prepare_references(
    item: Any,
    image_short_edge: int = REFERENCE_IMAGE_SHORT_EDGE,
    image_size_mode: str = REFERENCE_IMAGE_SIZE_MODE,
    image_max_pixels: int = 0,
    video_short_edge: int = REFERENCE_VIDEO_SHORT_EDGE,
    video_max_pixels: int = REFERENCE_VIDEO_MAX_PIXELS,
    video_sample_fps: float = REFERENCE_VIDEO_FPS,
) -> tuple[H3PreparedReference, ...]:
    assets = reference_assets(item)
    validate_reference_image_short_edge(image_short_edge)
    validate_reference_image_sizing(image_size_mode, image_max_pixels)
    validate_reference_video_sizing(video_short_edge, video_max_pixels)
    video_sample_fps = validate_reference_video_fps(video_sample_fps)
    target_size = getattr(item, "bucket_size", None) or getattr(item, "original_size", None)
    if image_size_mode == "target_area":
        if target_size is None or len(target_size) < 2:
            raise ValueError("H3 target-area reference sizing requires the target width and height")
        target_pixels = int(target_size[0]) * int(target_size[1])
        if image_max_pixels:
            target_pixels = min(target_pixels, image_max_pixels)
    else:
        target_pixels = 0
    target_frames = int(getattr(item, "frame_count", 0) or getattr(item, "content", np.empty((0,))).shape[0])
    if target_frames <= 0:
        targets = [asset for asset in getattr(item, "h3_media_assets", ()) if asset.role == "target"]
        target_frames = int(targets[0].metadata.get("frame_count", 0)) if len(targets) == 1 else 0
    if assets and target_frames <= 0:
        raise ValueError("H3 reference preparation requires the target frame count")

    prepared: list[H3PreparedReference] = []
    for asset in assets:
        kind = _kind(asset)
        if kind is H3ReferenceKind.IMAGE:
            prepared.append(
                H3PreparedReference(kind=kind, image=_prepare_image(asset, image_short_edge, image_size_mode, target_pixels))
            )
        elif kind is H3ReferenceKind.VIDEO:
            aligned = bool(asset.metadata.get("aligned_to_target", False))
            include_audio = bool(asset.metadata.get("include_audio", True))
            if aligned and include_audio:
                raise ValueError("aligned H3 video references must be visual-only")
            aligned_size = None
            if aligned:
                if target_size is None or len(target_size) < 2:
                    raise ValueError("aligned H3 video references require the target bucket size")
                aligned_size = (int(target_size[1]), int(target_size[0]))
            source_fps = None
            if aligned_size is None:
                if video_sample_fps:
                    frames, source_fps = _prepare_video(
                        asset, target_frames, video_short_edge, video_max_pixels, video_sample_fps, with_source_fps=True
                    )
                else:
                    frames = _prepare_video(asset, target_frames, video_short_edge, video_max_pixels, video_sample_fps)
            else:
                frames = _prepare_video(
                    asset,
                    target_frames,
                    video_short_edge,
                    video_max_pixels,
                    video_sample_fps,
                    aligned_size=aligned_size,
                )
            # The H3 video VAE accepts only 17n+5 frames (or a single image).
            # Trim once at the shared preparation boundary so Qwen's visual
            # presentation, the DiT latent rows, and any paired soundtrack all
            # describe the same temporal span: the soundtrack is cropped or
            # zero-padded to temporal_shape(frames).audio_samples below.
            frames = frames[: trim_reference_frames(frames.shape[0])]
            prepared.append(
                H3PreparedReference(
                    kind=kind,
                    frames=frames,
                    # A subsampled reference spans the whole clip while its paired
                    # soundtrack still covers the clip's opening span: audio cannot
                    # be subsampled without pitch artefacts, so the crop rule below
                    # is the same one the truncation path uses.
                    waveform=_prepare_audio(_reference_audio_asset(asset), frames.shape[0]) if include_audio else None,
                    sample_fps=video_sample_fps or float(VIDEO_FPS),
                    aligned_to_target=aligned,
                    source_fps=source_fps,
                )
            )
        else:
            waveform = _prepare_audio(asset, target_frames)
            if waveform is None:
                raise ValueError(f"H3 audio reference produced no waveform: {asset.path}")
            prepared.append(H3PreparedReference(kind=kind, waveform=waveform))
    # No visual-composition guard: see ``reference_assets``. An audio-only set
    # presents to Qwen as text alone (reference audio is never shown to it) and
    # packs as a kind=2-only reference prefix.
    return tuple(prepared)


def reference_variant_kind(kind: H3ReferenceKind, modality: str, *, has_audio: bool) -> H3ReferenceKind | None:
    """Resolve the same surviving kind for prepared media and cached latent rows."""
    if modality == "av" or kind is H3ReferenceKind.IMAGE:
        return kind
    if modality == "video":
        return kind if kind is H3ReferenceKind.VIDEO else None
    return H3ReferenceKind.AUDIO if has_audio or kind is H3ReferenceKind.AUDIO else None


def reference_modality_variant(references: tuple[H3PreparedReference, ...], modality: str) -> tuple[H3PreparedReference, ...]:
    """Project a reference set onto one drawn modality.

    ``video`` keeps images and silent video, so it needs a visual reference to
    survive. ``audio`` keeps images, audio references and the soundtrack of any
    sound-bearing video, so an audio-only set survives it unchanged -- the
    variant is then the identity, exactly the ``av`` set. The only requirement
    is that something survives: a variant that keeps no reference at all would
    silently turn a Ref2VA sample into a T2VA one.
    """
    if modality == "av":
        return references
    selected: list[H3PreparedReference] = []
    for reference in references:
        kind = reference_variant_kind(reference.kind, modality, has_audio=reference.has_audio)
        if kind is None:
            continue
        if kind is H3ReferenceKind.VIDEO:
            selected.append(replace(reference, waveform=None))
        elif kind is not reference.kind:
            selected.append(H3PreparedReference(kind=kind, waveform=reference.waveform))
        else:
            selected.append(reference)
    if not selected:
        raise ValueError(f"H3 stochastic {modality}-reference variant keeps no reference")
    return tuple(selected)
