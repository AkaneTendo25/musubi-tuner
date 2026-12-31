from __future__ import annotations

import glob
from importlib.util import find_spec
import os
from typing import Optional, Union, TYPE_CHECKING

import numpy as np
from PIL import Image, ImageOps
import cv2
import av

from musubi_tuner.dataset.vfr_utils import (
    _monotonic_relative_times,
    analyze_pts_timing,
    demux_clip_timing,
    format_vfr_warning,
    frame_duration_seconds,
    frame_timestamp_seconds,
    resample_indices_at_times,
    resample_indices_by_pts,
    stream_end_seconds,
    stream_rates,
    validate_vfr_policy,
)

if TYPE_CHECKING:
    from musubi_tuner.dataset.bucket import BucketSelector

import logging

logger = logging.getLogger(__name__)


IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".PNG", ".JPG", ".JPEG", ".WEBP", ".BMP", ".avif", ".AVIF"]


if find_spec("jxlpy") is not None:  # JPEG-XL on Linux
    from jxlpy import JXLImagePlugin  # noqa: F401 # type: ignore

    IMAGE_EXTENSIONS.extend([".jxl", ".JXL"])

if find_spec("pillow_jxl") is not None:  # JPEG-XL on Windows
    import pillow_jxl  # noqa: F401 # type: ignore

    IMAGE_EXTENSIONS.extend([".jxl", ".JXL"])

VIDEO_EXTENSIONS = [
    ".mp4",
    ".webm",
    ".avi",
    ".mkv",
    ".mov",
    ".flv",
    ".wmv",
    ".m4v",
    ".mpg",
    ".mpeg",
    ".MP4",
    ".WEBM",
    ".AVI",
    ".MKV",
    ".MOV",
    ".FLV",
    ".WMV",
    ".M4V",
    ".MPG",
    ".MPEG",
]  # some of them are not tested


def glob_images(directory, base="*", caption_extension=None):
    img_paths = []
    for ext in IMAGE_EXTENSIONS:
        if base == "*":
            img_paths.extend(glob.glob(os.path.join(glob.escape(directory), base + ext)))
        else:
            img_paths.extend(glob.glob(glob.escape(os.path.join(directory, base + ext))))
    img_paths = list(set(img_paths))  # remove duplicates

    # check for caption files and only keep images with captions
    if caption_extension is not None:
        caption_paths = glob.glob(os.path.join(glob.escape(directory), "*" + caption_extension))
        caption_bases = set()
        for caption_path in caption_paths:
            caption_base = os.path.splitext(os.path.basename(caption_path))[0]
            caption_bases.add(caption_base)
        filtered_img_paths = []
        for img_path in img_paths:
            img_base = os.path.splitext(os.path.basename(img_path))[0]
            if img_base in caption_bases:
                filtered_img_paths.append(img_path)
        img_paths = filtered_img_paths

    img_paths.sort()
    return img_paths


def glob_videos(directory, base="*"):
    video_paths = []
    for ext in VIDEO_EXTENSIONS:
        if base == "*":
            video_paths.extend(glob.glob(os.path.join(glob.escape(directory), base + ext)))
        else:
            video_paths.extend(glob.glob(glob.escape(os.path.join(directory, base + ext))))
    video_paths = list(set(video_paths))  # remove duplicates
    video_paths.sort()
    return video_paths


def divisible_by(num: int, divisor: int) -> int:
    return num - num % divisor


def resize_image_to_bucket(image: Union[Image.Image, np.ndarray], bucket_reso: tuple[int, int]) -> np.ndarray:
    """
    Resize the image to the bucket resolution.

    bucket_reso: **(width, height)**
    """
    is_pil_image = isinstance(image, Image.Image)
    if is_pil_image:
        image_width, image_height = image.size
    else:
        image_height, image_width = image.shape[:2]

    if bucket_reso == (image_width, image_height):
        return np.array(image) if is_pil_image else image

    bucket_width, bucket_height = bucket_reso

    # resize the image to the bucket resolution to match the short side
    scale_width = bucket_width / image_width
    scale_height = bucket_height / image_height
    scale = max(scale_width, scale_height)
    image_width = int(image_width * scale + 0.5)
    image_height = int(image_height * scale + 0.5)

    if scale > 1:
        image = Image.fromarray(image) if not is_pil_image else image
        image = image.resize((image_width, image_height), Image.LANCZOS)
        image = np.array(image)
    else:
        image = np.array(image) if is_pil_image else image
        image = cv2.resize(image, (image_width, image_height), interpolation=cv2.INTER_AREA)

    # crop the image to the bucket resolution
    crop_left = (image_width - bucket_width) // 2
    crop_top = (image_height - bucket_height) // 2
    image = image[crop_top : crop_top + bucket_height, crop_left : crop_left + bucket_width]
    return image


def _decode_video_file_cfr(
    video_path: str,
    start_frame: Optional[int],
    end_frame: Optional[int],
    bucket_selector: Optional[BucketSelector],
    bucket_reso: Optional[tuple[int, int]],
    source_fps: Optional[float],
    target_fps: Optional[float],
    *,
    collect_timing: bool,
) -> tuple[list[np.ndarray], list[float | None], float | None, float | None, float | None, float | None, list[int]]:
    video: list[np.ndarray] = []
    timestamps: list[float | None] = []
    avg_fps = r_fps = guessed_fps = tb = None

    with av.open(video_path) as container:
        if collect_timing and container.streams.video:
            avg_fps, r_fps, guessed_fps, tb = stream_rates(container.streams.video[0])

        selected_source_indices: list[int] = []
        if source_fps is None or target_fps is None:
            for i, frame in enumerate(container.decode(video=0)):
                if collect_timing:
                    timestamps.append(frame_timestamp_seconds(frame, tb))
                if start_frame is not None and i < start_frame:
                    continue
                if end_frame is not None and i >= end_frame:
                    break
                pil_frame = frame.to_image()

                if bucket_selector is not None and bucket_reso is None:
                    bucket_reso = bucket_selector.get_bucket_resolution(pil_frame.size)  # calc resolution from first frame

                if bucket_reso is not None:
                    arr = resize_image_to_bucket(pil_frame, bucket_reso)
                else:
                    arr = np.array(pil_frame)

                video.append(arr)
                selected_source_indices.append(i)
        else:
            frame_index_delta = target_fps / source_fps  # example: 16 / 30 = 0.5333
            frame_index_with_fraction = 0.0
            previous_frame_index = -1
            for src_idx, frame in enumerate(container.decode(video=0)):
                if collect_timing:
                    timestamps.append(frame_timestamp_seconds(frame, tb))
                target_frame_index = int(frame_index_with_fraction)
                frame_index_with_fraction += frame_index_delta

                if target_frame_index == previous_frame_index:  # drop this frame
                    continue

                previous_frame_index = target_frame_index

                if start_frame is not None and target_frame_index < start_frame:
                    continue
                if end_frame is not None and target_frame_index >= end_frame:
                    break
                pil_frame = frame.to_image()

                if bucket_selector is not None and bucket_reso is None:
                    bucket_reso = bucket_selector.get_bucket_resolution(pil_frame.size)  # calc resolution from first frame

                if bucket_reso is not None:
                    arr = resize_image_to_bucket(pil_frame, bucket_reso)
                else:
                    arr = np.array(pil_frame)

                video.append(arr)
                selected_source_indices.append(src_idx)

    return video, timestamps, avg_fps, r_fps, guessed_fps, tb, selected_source_indices


def _scan_video_file_pts(
    video_path: str,
    *,
    max_duration_s: Optional[float] = None,
) -> tuple[list[float | None], float | None, float | None, float | None, float | None, float | None]:
    timestamps: list[float | None] = []
    avg_fps = r_fps = guessed_fps = tb = None
    last_dur: Optional[float] = None
    last_ts: Optional[float] = None
    t0: Optional[float] = None
    truncated = False
    with av.open(video_path) as container:
        stream = container.streams.video[0] if container.streams.video else None
        if stream is not None:
            avg_fps, r_fps, guessed_fps, tb = stream_rates(stream)
        for frame in container.decode(video=0):
            ts = frame_timestamp_seconds(frame, tb)
            timestamps.append(ts)
            # Always record the actual final frame's duration/timestamp (never reuse a prior frame's values).
            last_dur = frame_duration_seconds(frame, tb)
            last_ts = ts
            if ts is not None:
                if t0 is None:
                    t0 = ts
                elif max_duration_s is not None and len(timestamps) >= 3 and (ts - t0) > max_duration_s:
                    truncated = True
                    break
        if last_dur is None and not truncated and stream is not None and last_ts is not None:
            end_s = stream_end_seconds(stream, tb)
            if end_s is not None and end_s > last_ts:
                last_dur = end_s - last_ts
    return timestamps, avg_fps, r_fps, guessed_fps, tb, last_dur


def _materialize_video_file_indices(
    video_path: str,
    selected_indices: list[int],
    bucket_selector: Optional[BucketSelector],
    bucket_reso: Optional[tuple[int, int]],
) -> list[np.ndarray]:
    if not selected_indices:
        return []
    needed = set(selected_indices)
    max_needed = max(needed)
    resized_by_idx: dict[int, np.ndarray] = {}
    decoded_count = 0
    with av.open(video_path) as container:
        for i, frame in enumerate(container.decode(video=0)):
            decoded_count = i + 1
            if i in needed:
                pil_frame = frame.to_image()
                if bucket_selector is not None and bucket_reso is None:
                    bucket_reso = bucket_selector.get_bucket_resolution(pil_frame.size)
                if bucket_reso is not None:
                    arr = resize_image_to_bucket(pil_frame, bucket_reso)
                else:
                    arr = np.array(pil_frame)
                resized_by_idx[i] = arr
            if i >= max_needed:
                break
    missing = needed - set(resized_by_idx.keys())
    if missing:
        raise ValueError(
            f"Requested frame indices {sorted(missing)[:5]} could not be decoded from {video_path} (decoded {decoded_count} frames)"
        )
    # Copy repeated occurrences so callers mutating frame k never alias another held frame.
    seen: set[int] = set()
    output: list[np.ndarray] = []
    for idx in selected_indices:
        arr = resized_by_idx[idx]
        if idx in seen:
            output.append(arr.copy())
        else:
            seen.add(idx)
            output.append(arr)
    return output


def _materialize_image_dir_indices(
    image_files: list[str],
    selected_indices: list[int],
    bucket_selector: Optional[BucketSelector],
    bucket_reso: Optional[tuple[int, int]],
    *,
    source_dir: Optional[str] = None,
) -> list[np.ndarray]:
    if not selected_indices:
        return []
    out_of_range = sorted({idx for idx in selected_indices if idx < 0 or idx >= len(image_files)})
    if out_of_range:
        label = source_dir or "image directory"
        raise ValueError(f"Requested frame indices {out_of_range[:5]} out of range for {label} ({len(image_files)} files)")
    loaded_by_idx: dict[int, np.ndarray] = {}
    for idx in sorted(set(selected_indices)):
        with Image.open(image_files[idx]) as raw_image:
            image = ImageOps.exif_transpose(raw_image).convert("RGB")
        if bucket_selector is not None and bucket_reso is None:
            bucket_reso = bucket_selector.get_bucket_resolution(image.size)
        arr = np.array(image)
        if bucket_reso is not None:
            arr = resize_image_to_bucket(arr, bucket_reso)
        loaded_by_idx[idx] = arr
    seen: set[int] = set()
    output: list[np.ndarray] = []
    for idx in selected_indices:
        arr = loaded_by_idx[idx]
        if idx in seen:
            output.append(arr.copy())
        else:
            seen.add(idx)
            output.append(arr)
    return output


def _selected_relative_times(
    timestamps: list[float | None],
    selected_source_indices: list[int],
    fallback_fps: Optional[float],
) -> Optional[list[float]]:
    if not selected_source_indices:
        return None
    if not timestamps or not any(ts is not None for ts in timestamps):
        if fallback_fps is not None and fallback_fps > 0.0:
            return [idx / float(fallback_fps) for idx in selected_source_indices]
        return None
    rel = _monotonic_relative_times(timestamps, fallback_fps=fallback_fps)
    if max(selected_source_indices) >= len(rel):
        return None
    return [rel[idx] for idx in selected_source_indices]


def load_video_with_timing_map(
    video_path: str,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    bucket_selector: Optional[BucketSelector] = None,
    bucket_reso: Optional[tuple[int, int]] = None,
    source_fps: Optional[float] = None,
    target_fps: Optional[float] = None,
    vfr_policy: str = "warn",
    vfr_target_fps: Optional[float] = None,
    force_cfr_fps: Optional[float] = None,
    selection_indices: Optional[list[int]] = None,
    paired_frame_times_s: Optional[list[float]] = None,
) -> tuple[list[np.ndarray], Optional[list[int]], Optional[float], Optional[list[float]]]:
    """Decode video or image sequence and return ``(frames, normalized_indices, normalized_cfr_fps, frame_times_s)``.

    - ``normalized_indices`` and ``normalized_cfr_fps`` are non-None only when PTS-based CFR
      normalization was applied to this clip.
    - ``frame_times_s`` carries the exact relative timestamps (seconds from clip start) of the
      returned frames whenever available (including legacy CFR decoding with arbitrary
      ``source_fps``/``target_fps`` and slicing), allowing paired VFR controls/masks to align
      1-to-1 with a CFR target even when ``source_fps < target_fps``.
    """
    vfr_policy = validate_vfr_policy(vfr_policy)

    if os.path.isfile(video_path):
        if force_cfr_fps is not None:
            max_dur = ((end_frame + 1) / force_cfr_fps) if (end_frame is not None and force_cfr_fps > 0) else None
            scan_ts, _, _, _, _, last_dur = _scan_video_file_pts(video_path, max_duration_s=max_dur)
            if any(ts is not None for ts in scan_ts):
                all_indices = resample_indices_by_pts(
                    scan_ts,
                    force_cfr_fps,
                    max_output_frames=end_frame,
                    last_frame_duration_s=last_dur,
                )
                sliced = all_indices[start_frame:end_frame]
                start_slot = start_frame or 0
                out_times = [(start_slot + k) / force_cfr_fps for k in range(len(sliced))]
                return (
                    _materialize_video_file_indices(video_path, sliced, bucket_selector, bucket_reso),
                    sliced,
                    force_cfr_fps,
                    out_times,
                )
            if selection_indices is not None:
                return (
                    _materialize_video_file_indices(video_path, selection_indices, bucket_selector, bucket_reso),
                    selection_indices,
                    force_cfr_fps,
                    None,
                )

        if vfr_policy == "ignore":
            video, _, _, _, _, _, _ = _decode_video_file_cfr(
                video_path,
                start_frame,
                end_frame,
                bucket_selector,
                bucket_reso,
                source_fps,
                target_fps,
                collect_timing=False,
            )
            return video, None, None, None

        # Fast clip-level demux pre-scan flags clips needing full decoded PTS verification
        # (late VFR transitions, header disagreement, missing packet PTS, or DTS anomalies).
        clip_timing = demux_clip_timing(video_path)
        needs_full_scan = clip_timing.is_vfr or clip_timing.header_vfr or clip_timing.needs_decoded_verification

        if vfr_policy == "cfr":
            cfr_fps = target_fps if target_fps is not None else vfr_target_fps
            if not needs_full_scan:
                video, timestamps, avg_fps, r_fps, guessed_fps, tb, selected_src = _decode_video_file_cfr(
                    video_path,
                    start_frame,
                    end_frame,
                    bucket_selector,
                    bucket_reso,
                    source_fps,
                    target_fps,
                    collect_timing=True,
                )
                timing = analyze_pts_timing(timestamps, avg_fps=avg_fps, r_fps=r_fps, guessed_fps=guessed_fps, time_base=tb)
                if not timing.is_vfr or not any(ts is not None for ts in timestamps):
                    frame_times = _selected_relative_times(
                        timestamps, selected_src, timing.effective_fps or clip_timing.effective_fps or source_fps
                    )
                    return video, None, None, frame_times

            # Confirm VFR strictly from decoded frame PTS across the full clip so ambiguous
            # packet metadata (missing packet PTS / irregular DTS) never triggers a false positive.
            scan_ts, avg_fps, r_fps, guessed_fps, tb, last_dur = _scan_video_file_pts(video_path)
            timing = analyze_pts_timing(scan_ts, avg_fps=avg_fps, r_fps=r_fps, guessed_fps=guessed_fps, time_base=tb)
            if not timing.is_vfr or not any(ts is not None for ts in scan_ts):
                video, _, _, _, _, _, selected_src = _decode_video_file_cfr(
                    video_path,
                    start_frame,
                    end_frame,
                    bucket_selector,
                    bucket_reso,
                    source_fps,
                    target_fps,
                    collect_timing=False,
                )
                frame_times = _selected_relative_times(
                    scan_ts, selected_src, timing.effective_fps or clip_timing.effective_fps or source_fps
                )
                return video, None, None, frame_times

            if paired_frame_times_s is not None:
                logger.warning(
                    format_vfr_warning(
                        video_path,
                        timing,
                        action=f"aligning to paired target timeline ({len(paired_frame_times_s)} frames)",
                    )
                )
                aligned = resample_indices_at_times(
                    scan_ts,
                    paired_frame_times_s,
                    fallback_fps=timing.effective_fps,
                )
                return (
                    _materialize_video_file_indices(video_path, aligned, bucket_selector, bucket_reso),
                    aligned,
                    None,
                    list(paired_frame_times_s),
                )

            grid_fps = cfr_fps or timing.effective_fps or 24.0
            logger.warning(
                format_vfr_warning(
                    video_path,
                    timing,
                    action=f"normalizing to CFR at {grid_fps:.3f} fps",
                )
            )
            all_indices = resample_indices_by_pts(
                scan_ts,
                grid_fps,
                fallback_fps=timing.effective_fps,
                max_output_frames=end_frame,
                last_frame_duration_s=last_dur,
            )
            sliced = all_indices[start_frame:end_frame]
            start_slot = start_frame or 0
            out_times = [(start_slot + k) / grid_fps for k in range(len(sliced))]
            return (
                _materialize_video_file_indices(video_path, sliced, bucket_selector, bucket_reso),
                sliced,
                grid_fps,
                out_times,
            )

        # vfr_policy in ("warn", "error")
        if needs_full_scan:
            scan_ts, avg_fps, r_fps, guessed_fps, tb, _ = _scan_video_file_pts(video_path)
            timing = analyze_pts_timing(scan_ts, avg_fps=avg_fps, r_fps=r_fps, guessed_fps=guessed_fps, time_base=tb)
            if timing.is_vfr:
                if vfr_policy == "error":
                    raise ValueError(format_vfr_warning(video_path, timing, action="rejected by vfr_policy='error'"))
                logger.warning(
                    format_vfr_warning(
                        video_path,
                        timing,
                        action="decoding by frame index (set vfr_policy='cfr' to normalize)",
                    )
                )
            video, _, _, _, _, _, selected_src = _decode_video_file_cfr(
                video_path,
                start_frame,
                end_frame,
                bucket_selector,
                bucket_reso,
                source_fps,
                target_fps,
                collect_timing=False,
            )
            frame_times = _selected_relative_times(
                scan_ts, selected_src, timing.effective_fps or clip_timing.effective_fps or source_fps
            )
            return video, None, None, frame_times

        video, timestamps, avg_fps, r_fps, guessed_fps, tb, selected_src = _decode_video_file_cfr(
            video_path,
            start_frame,
            end_frame,
            bucket_selector,
            bucket_reso,
            source_fps,
            target_fps,
            collect_timing=True,
        )
        timing = analyze_pts_timing(timestamps, avg_fps=avg_fps, r_fps=r_fps, guessed_fps=guessed_fps, time_base=tb)
        if timing.is_vfr:
            if vfr_policy == "error":
                raise ValueError(format_vfr_warning(video_path, timing, action="rejected by vfr_policy='error'"))
            logger.warning(
                format_vfr_warning(
                    video_path,
                    timing,
                    action="decoding by frame index (set vfr_policy='cfr' to normalize)",
                )
            )
        frame_times = _selected_relative_times(
            timestamps, selected_src, timing.effective_fps or clip_timing.effective_fps or source_fps
        )
        return video, None, None, frame_times

    # load images in the directory
    image_files = glob_images(video_path)
    image_files.sort()
    if selection_indices is not None:
        return (
            _materialize_image_dir_indices(image_files, selection_indices, bucket_selector, bucket_reso, source_dir=video_path),
            selection_indices,
            force_cfr_fps,
            None,
        )

    video = []
    if source_fps is None or target_fps is None:
        for i in range(len(image_files)):
            if start_frame is not None and i < start_frame:
                continue
            if end_frame is not None and i >= end_frame:
                break

            image_file = image_files[i]
            with Image.open(image_file) as raw_image:
                image = ImageOps.exif_transpose(raw_image).convert("RGB")

            if bucket_selector is not None and bucket_reso is None:
                bucket_reso = bucket_selector.get_bucket_resolution(image.size)  # calc resolution from first frame
            image = np.array(image)
            if bucket_reso is not None:
                image = resize_image_to_bucket(image, bucket_reso)

            video.append(image)
    else:
        frame_index_delta = target_fps / source_fps  # example: 16 / 30 = 0.5333
        frame_index_with_fraction = 0.0
        previous_frame_index = -1
        for i in range(len(image_files)):
            target_frame_index = int(frame_index_with_fraction)
            frame_index_with_fraction += frame_index_delta

            if target_frame_index == previous_frame_index:  # drop this frame
                continue

            previous_frame_index = target_frame_index

            if start_frame is not None and target_frame_index < start_frame:
                continue
            if end_frame is not None and target_frame_index >= end_frame:
                break

            image_file = image_files[i]
            with Image.open(image_file) as raw_image:
                image = ImageOps.exif_transpose(raw_image).convert("RGB")

            if bucket_selector is not None and bucket_reso is None:
                bucket_reso = bucket_selector.get_bucket_resolution(image.size)  # calc resolution from first frame
            image = np.array(image)
            if bucket_reso is not None:
                image = resize_image_to_bucket(image, bucket_reso)

            video.append(image)

    return video, None, None, None


def load_video(
    video_path: str,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    bucket_selector: Optional[BucketSelector] = None,
    bucket_reso: Optional[tuple[int, int]] = None,
    source_fps: Optional[float] = None,
    target_fps: Optional[float] = None,
    vfr_policy: str = "warn",
    vfr_target_fps: Optional[float] = None,
) -> list[np.ndarray]:
    """
    bucket_reso: if given, resize the video to the bucket resolution, (width, height)
    vfr_policy: how to handle Variable Frame Rate (VFR) video files:
        ``"warn"`` (default): log a warning on VFR while keeping frame-index decoding,
        ``"cfr"``: normalize VFR clips onto a constant-rate PTS grid (``target_fps`` or ``vfr_target_fps``),
        ``"error"``: raise ``ValueError`` on VFR clips,
        ``"ignore"``: skip VFR detection entirely.
    """
    frames, _, _, _ = load_video_with_timing_map(
        video_path,
        start_frame=start_frame,
        end_frame=end_frame,
        bucket_selector=bucket_selector,
        bucket_reso=bucket_reso,
        source_fps=source_fps,
        target_fps=target_fps,
        vfr_policy=vfr_policy,
        vfr_target_fps=vfr_target_fps,
    )
    return frames
