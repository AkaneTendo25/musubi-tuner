"""Offline H3 video views. TOML resolution is [width, height], both multiples of 16."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import toml
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

CACHE_PREPROCESS_VERSION = "h3_vae_decoder_v1"


@dataclass(frozen=True)
class VideoVAEViewSpec:
    view_id: str
    video_path: Path
    cache_path: Path
    frame_offset: int
    num_frames: int
    target_height: int
    target_width: int
    is_replay: bool = False
    sample_weight: float = 1.0
    repeat_count: int = 1
    category: str = ""
    batch_size: int = 1


def expected_latent_frames(num_frames: int) -> int:
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    return math.ceil(num_frames / 17) * 5 - 3


def temporal_windows_for_clip(num_frames: int) -> tuple[tuple[int, int], ...]:
    tokens = expected_latent_frames(num_frames)
    windows = tuple(
        (i * 5, i * 17) for i in range(max(1, (tokens - 7) // 5 + 1)) if i * 5 + 7 <= tokens and i * 17 + 22 <= num_frames
    )
    if not windows:
        raise ValueError("A decoder view requires at least 22 frames")
    return windows


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _resolve(base: Path, name: str) -> Path:
    path = Path(name)
    if not path.is_absolute() and ((base / path).exists() or not path.exists()):
        path = base / path
    return path.resolve()


def _records(config, base):
    directory, manifest = config.get("video_directory"), config.get("video_jsonl_file")
    if bool(directory) == bool(manifest):
        raise ValueError("Specify exactly one of video_directory and video_jsonl_file")
    if directory:
        for path in sorted(_resolve(base, directory).iterdir()):
            if path.is_file() and path.suffix.lower() in {
                ".mp4",
                ".mkv",
                ".mov",
                ".avi",
                ".webm",
                ".m4v",
                ".mpg",
                ".mpeg",
                ".wmv",
                ".flv",
            }:
                yield path, {}
    else:
        path = _resolve(base, manifest)
        with path.open(encoding="utf-8-sig") as src:
            for n, line in enumerate(src, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not row.get("video_path"):
                    raise ValueError(f"Missing video_path at line {n}")
                yield _resolve(path.parent, row["video_path"]), row


def _views(config, row, replay):
    if "views" in row:
        views = row["views"]
    elif "frame_offset" in row or "num_frames" in row:
        views = [{"offset": row.get("frame_offset", 0), "length": row.get("num_frames", 56)}]
    elif "clip_views" in config:
        views = config["clip_views"]
    else:
        offsets = config.get("frame_offsets", [0])
        lengths = config.get("clip_lengths", [56])
        if len(offsets) != len(lengths):
            raise ValueError("frame_offsets and clip_lengths must have equal lengths")
        views = [{"offset": o, "length": n} for o, n in zip(offsets, lengths)]
    if not isinstance(views, list) or not views:
        raise ValueError("Expected a non-empty list of clip views")
    pairs = [(_integer(v["offset"], "offset", 0), _integer(v["length"], "length")) for v in views]
    extra = config.get("extra_offset_view", False)
    if type(extra) is not bool or type(replay) is not bool:
        raise ValueError("is_replay and extra_offset_view must be boolean")
    if extra and not replay and "views" not in row and any(n >= 44 for _, n in pairs):
        pairs.append((5, 39))
    return dict.fromkeys(pairs)


def parse_dataset_config(dataset_config: str | Path, fingerprint_mode: Literal["stat", "name"] = "stat") -> list[VideoVAEViewSpec]:
    """Expand directory or JSONL datasets in stable order. Resolution is [W, H].

    JSONL width and height describe source media. The dataset resolution controls resizing.
    Explicit row views replace configured views. Shorthand offsets and lengths are paired by index.
    """
    path = Path(dataset_config).resolve()
    data = toml.load(str(path))
    if fingerprint_mode not in ("stat", "name"):
        raise ValueError("Expected stat or name fingerprint")
    sources = {}
    specs = []
    if not data.get("datasets"):
        raise ValueError("Expected [[datasets]]")
    for dataset in data["datasets"]:
        config = {**data.get("general", {}), **dataset}
        if "frame_offsets" in dataset or "clip_lengths" in dataset:
            config.pop("clip_views", None)
        cache = config.get("latent_cache_directory") or config.get("cache_directory")
        if not cache:
            raise ValueError("Expected latent_cache_directory or cache_directory")
        cache = _resolve(path.parent, cache)
        resolution = config.get("resolution", [864, 480])
        width, height = (resolution, resolution) if isinstance(resolution, int) else resolution
        if any(_integer(n, "resolution", 256) % 16 for n in (width, height)):
            raise ValueError("resolution [W, H] must contain multiples of 16")
        repeats = _integer(config.get("num_repeats", 1), "num_repeats")
        batch = _integer(config.get("batch_size", 1), "batch_size")
        for video, row in _records(config, path.parent):
            replay = row.get("is_replay", config.get("is_replay", False))
            weight = row.get("sample_weight", config.get("sample_weight", 1.0))
            if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
                raise ValueError("sample_weight must be finite and nonnegative")
            category = row.get("category", row.get("bucket", ""))
            if not isinstance(category, str):
                raise ValueError("category or bucket must be a string")
            for name in ("width", "height"):
                if name in row:
                    _integer(row[name], name)
            clip = row.get("clip_id", video.stem)
            identity = str(video)
            if fingerprint_mode == "name":
                identity = video.name
                resolved = video.resolve()
                if sources.setdefault((cache, identity), resolved) != resolved:
                    raise ValueError(f"Duplicate video basename in shared cache: {identity}")
            digest = hashlib.sha256(identity.encode()).hexdigest()[:20]
            for offset, length in _views(config, row, replay):
                temporal_windows_for_clip(length)
                suffix = f"{digest}_o{offset}_{length}f_{width}x{height}"
                specs.append(
                    VideoVAEViewSpec(
                        f"{clip}_{suffix}",
                        video,
                        cache / f"{suffix}.safetensors",
                        offset,
                        length,
                        height,
                        width,
                        replay,
                        float(weight),
                        repeats,
                        category,
                        batch,
                    )
                )
    return specs


def _motion_tile(gt_win, tile_size, fragment):
    height, width = gt_win.shape[1:3]
    if tile_size <= 0 or tile_size % 16 or tile_size > min(height, width):
        raise ValueError("Invalid aligned tile size")
    sub = gt_win[1:16:2, ::4, ::4].astype(np.float32) / 255.0
    if len(sub) < 2:
        return (height - tile_size) // 32 * 16, (width - tile_size) // 32 * 16
    motion = np.abs(sub[1:] - sub[:-1]).mean(axis=(0, 3))
    gray = 0.299 * sub[0, ..., 0] + 0.587 * sub[0, ..., 1] + 0.114 * sub[0, ..., 2]
    if fragment:
        threshold = max(0.035, float(np.percentile(motion, 75)) * 1.15)
        score = np.maximum(0.0, motion - threshold) * (np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)) + 0.04)
    else:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        score = motion * (np.sqrt(gx * gx + gy * gy + 1e-8) + 0.05)
    k = tile_size // 4
    ii = cv2.integral(score)
    sums = ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]
    if fragment and float(sums.max()) <= 1e-6:
        return find_motion_contour_tile(gt_win, tile_size)
    y, x = np.unravel_index(int(np.argmax(sums)), sums.shape)
    return min(height - tile_size, int(y) // 4 * 16), min(width - tile_size, int(x) // 4 * 16)


def find_motion_contour_tile(gt_win: np.ndarray, tile_size: int = 256) -> tuple[int, int]:
    return _motion_tile(gt_win, tile_size, False)


def find_small_fragment_tile(gt_win: np.ndarray, tile_size: int = 256) -> tuple[int, int]:
    return _motion_tile(gt_win, tile_size, True)


def compute_view_cache_key(
    view: VideoVAEViewSpec,
    vae_sha256: str,
    fingerprint_mode: Literal["stat", "name"] = "stat",
    encoder_dtype="fp16",
    video_backend="pyav",
) -> str:
    if fingerprint_mode == "stat":
        stat = view.video_path.stat()
        fingerprint = (str(view.video_path.resolve()), stat.st_size, stat.st_mtime_ns)
    elif fingerprint_mode == "name":
        fingerprint = view.video_path.name
    else:
        raise ValueError("Expected stat or name fingerprint")
    parts = [
        vae_sha256,
        CACHE_PREPROCESS_VERSION,
        view.frame_offset,
        view.num_frames,
        view.target_height,
        view.target_width,
        "float16",
        encoder_dtype,
        video_backend,
        fingerprint_mode,
        fingerprint,
    ]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _metadata(view, vae_sha256, mode, encoder_dtype="fp16", video_backend="pyav"):
    return dict(
        cache_key=compute_view_cache_key(view, vae_sha256, mode, encoder_dtype, video_backend),
        encoder_dtype=encoder_dtype,
        video_backend=video_backend,
        vae_sha256=vae_sha256,
        preprocess_version=CACHE_PREPROCESS_VERSION,
        frame_offset=str(view.frame_offset),
        num_frames=str(view.num_frames),
        height=str(view.target_height),
        width=str(view.target_width),
        latent_dtype="float16",
        windows=json.dumps(temporal_windows_for_clip(view.num_frames)),
        fingerprint_mode=mode,
    )


def _validate(view, tensors):
    shape = (24, expected_latent_frames(view.num_frames), view.target_height // 16, view.target_width // 16)
    if tensors["latents"].shape != shape or tensors["latents"].dtype != torch.float16:
        raise ValueError("Invalid cached latents")
    if not torch.isfinite(tensors["latents"]).all():
        raise ValueError("Nonfinite cached latents")
    for name in ("contour_coords", "fragment_coords"):
        coords = tensors[name]
        if coords.shape != (len(temporal_windows_for_clip(view.num_frames)), 2) or coords.dtype != torch.int32:
            raise ValueError(f"Invalid cached {name}")
        for y, x in coords.tolist():
            if y % 16 or x % 16 or not (0 <= y <= view.target_height - 256 and 0 <= x <= view.target_width - 256):
                raise ValueError(f"Out-of-bounds {name}")


def read_view_cache(
    view: VideoVAEViewSpec,
    vae_sha256: str | None = None,
    fingerprint_mode="stat",
    encoder_dtype: str | None = None,
    video_backend: str | None = None,
):
    with safe_open(str(view.cache_path), framework="pt", device="cpu") as src:
        meta = src.metadata() or {}
        expected = _metadata(
            view,
            vae_sha256 or meta.get("vae_sha256", ""),
            fingerprint_mode,
            meta.get("encoder_dtype", "") if encoder_dtype is None else encoder_dtype,
            meta.get("video_backend", "") if video_backend is None else video_backend,
        )
        if not expected["vae_sha256"] or any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Stale video cache for {view.view_id}")
        tensors = {key: src.get_tensor(key) for key in ("latents", "contour_coords", "fragment_coords")}
    _validate(view, tensors)
    return tensors


def cache_is_valid(view, vae_sha256, fingerprint_mode="stat", encoder_dtype: str | None = None, video_backend: str | None = None):
    try:
        read_view_cache(view, vae_sha256, fingerprint_mode, encoder_dtype, video_backend)
    except (OSError, ValueError, KeyError, SafetensorError, RuntimeError):
        return False
    return True


def prepare_view(view, video_backend="pyav"):
    from .video_vae_dataset import decode_video_window_u8

    rgb = decode_video_window_u8(
        view.video_path, view.frame_offset, view.num_frames, view.target_height, view.target_width, video_backend
    )
    windows = temporal_windows_for_clip(view.num_frames)
    coords = {
        key: torch.tensor([fn(rgb[start : start + 22]) for _, start in windows], dtype=torch.int32)
        for key, fn in (("contour_coords", find_motion_contour_tile), ("fragment_coords", find_small_fragment_tile))
    }
    return rgb, coords


@torch.no_grad()
def cache_view(
    view: VideoVAEViewSpec,
    encoder,
    vae_sha256: str,
    *,
    video_backend="pyav",
    encoder_dtype="fp16",
    skip_existing=True,
    fingerprint_mode="stat",
    prepared=None,
) -> bool:
    """Return True when the view was encoded and atomically published."""
    if skip_existing and cache_is_valid(view, vae_sha256, fingerprint_mode, encoder_dtype, video_backend):
        return False
    metadata = _metadata(view, vae_sha256, fingerprint_mode, encoder_dtype, video_backend)
    rgb, coords = prepared if prepared is not None else prepare_view(view, video_backend)
    param = next(encoder.parameters())
    pixels = torch.from_numpy(rgb).permute(3, 0, 1, 2).unsqueeze(0).to(param.device).float() / 255.0
    mean = pixels.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
    std = pixels.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
    z = encoder.encode(((pixels - mean) / std).to(param.dtype)).squeeze(0).to(device="cpu", dtype=torch.float16)
    tensors = dict(latents=z.contiguous(), **coords)
    _validate(view, tensors)
    view.cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=view.cache_path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        save_file(tensors, str(name), metadata=metadata)
        os.replace(name, view.cache_path)
    finally:
        name.unlink(missing_ok=True)
    return True
