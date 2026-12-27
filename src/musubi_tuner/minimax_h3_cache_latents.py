from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors import safe_open

from musubi_tuner import cache_latents
from musubi_tuner.dataset import config_utils
from musubi_tuner.dataset.image_video_dataset import ItemInfo
from musubi_tuner.minimax_h3.architecture import IMAGE_FRAME_COUNT, VIDEO_SPATIAL_COMPRESSION, temporal_shape
from musubi_tuner.minimax_h3.backend import create_latent_encoder
from musubi_tuner.minimax_h3.cache import (
    H3_AUDIO_LOSS_MASK_KEY,
    H3_REFERENCE_ALIGNED_KEY,
    H3_REFERENCE_AUDIO_LENGTHS_KEY,
    H3_REFERENCE_AUDIO_ROWS_KEY,
    H3_REFERENCE_KINDS_KEY,
    H3_REFERENCE_TEMPORAL_CONTRACT_KEY,
    H3_REFERENCE_TEMPORAL_CONTRACT_VERSION,
    H3_REFERENCE_VIDEO_ROWS_KEY,
    H3_REFERENCE_VIDEO_SHAPES_KEY,
    H3_REFERENCE_VIDEO_SOURCE_FPS_KEY,
    H3_VIDEO_GEOMETRY_KEY,
    normalize_batch_tensors,
    reference_key_suffix,
    save_latent_cache_minimax_h3,
)
from musubi_tuner.minimax_h3.dataset import TARGET_AUDIO_FINGERPRINT_KEY, attach_h3_media, create_h3_dataset_group
from musubi_tuner.minimax_h3.image_training import (
    H3_ONE_FRAME_CACHE_FORMAT,
    H3_ONE_FRAME_CONTENT_FINGERPRINT_KEY,
    H3_ONE_FRAME_CONTROL_INDICES_KEY,
    H3_ONE_FRAME_LATENT_FINGERPRINT_KEY,
    H3_ONE_FRAME_TARGET_INDEX_KEY,
    H3_ONE_FRAME_TARGET_INDICES_KEY,
    add_image_training_arguments,
)
from musubi_tuner.minimax_h3.media import MediaModality
from musubi_tuner.minimax_h3.references import (
    REFERENCE_FINGERPRINT_KEY,
    REFERENCE_IMAGE_SHORT_EDGE,
    REFERENCE_IMAGE_SIZE_MODES,
    REFERENCE_VIDEO_FPS,
    REFERENCE_VIDEO_MAX_PIXELS,
    REFERENCE_VIDEO_SHORT_EDGE,
    reference_assets,
)

logger = logging.getLogger(__name__)
H3_LOSS_MASK_POOLING_KEY = "loss_mask_pooling_mode"
H3_LOSS_MASK_POOLING_CODES = {"max": 0, "average": 1, "nearest": 2}


def _expected_video_latent_frames(item: ItemInfo, *, one_frame: bool, still: bool) -> int | None:
    if one_frame:
        target_slots = getattr(item, "h3_one_frame_target_indices", None)
        return len(target_slots) if target_slots is not None else IMAGE_FRAME_COUNT
    if still:
        return IMAGE_FRAME_COUNT
    pixel_frames = getattr(item, "h3_image_frame_count", None)
    if pixel_frames is None:
        pixel_frames = getattr(item, "frame_count", None)
    if pixel_frames is None:
        content = getattr(item, "content", None)
        if content is not None and getattr(content, "ndim", 0) >= 4:
            pixel_frames = int(content.shape[0])
    if pixel_frames is None:
        return None
    return temporal_shape(int(pixel_frames)).video_latent_frames


def _target_schema_matches(item: ItemInfo, keys: set[str], one_frame: bool) -> bool:
    mode = getattr(item, "h3_target_mode", "av")
    target = next((asset for asset in getattr(item, "h3_media_assets", ()) if asset.role == "target"), None)
    still = target is not None and target.modality is MediaModality.IMAGE and getattr(item, "h3_image_mode", "none") == "none"
    video = mode != "audio"
    audio = one_frame or (mode in {"audio", "av"} and (not still or bool(target.metadata.get("audio_path"))))
    video_keys = {key for key in keys if re.fullmatch(r"latents_\d+x\d+x\d+_.+", key)}
    audio_keys = {key for key in keys if re.fullmatch(r"latents_audio_2x32x\d+_.+", key)}
    if len(video_keys) != int(video) or len(audio_keys) != int(audio):
        return False
    if (H3_AUDIO_LOSS_MASK_KEY in keys) != audio or (f"{H3_VIDEO_GEOMETRY_KEY}_int64" in keys) != (not video):
        return False

    bucket_size = getattr(item, "bucket_size", None)
    expected_hw: tuple[int, int] | None = None
    if bucket_size is not None and len(bucket_size) >= 2:
        expected_hw = (int(bucket_size[1]) // VIDEO_SPATIAL_COMPRESSION, int(bucket_size[0]) // VIDEO_SPATIAL_COMPRESSION)

    if video:
        video_match = re.fullmatch(r"latents_(\d+)x(\d+)x(\d+)_.+", next(iter(video_keys)))
        if video_match is None:
            return False
        cached_f, cached_h, cached_w = (int(part) for part in video_match.groups())
        if expected_hw is not None and (cached_h, cached_w) != expected_hw:
            return False
        try:
            expected_f = _expected_video_latent_frames(item, one_frame=one_frame, still=still)
        except (TypeError, ValueError):
            return False
        if expected_f is not None and cached_f != expected_f:
            return False

    # Conditioning masks are read at training time. Only loss masks are cached.
    masked = video and getattr(item, "loss_mask_content", None) is not None
    if "conditioning_mask" in keys or ("video_loss_mask" in keys) != masked:
        return False
    if (f"{H3_LOSS_MASK_POOLING_KEY}_int64" in keys) != masked:
        return False

    expected_slots = set()
    controls = ()
    if one_frame:
        multi = getattr(item, "h3_one_frame_target_indices", None) is not None
        expected_slots.add(f"{H3_ONE_FRAME_TARGET_INDICES_KEY if multi else H3_ONE_FRAME_TARGET_INDEX_KEY}_int64")
        controls = item.h3_one_frame_control_indices
        if controls:
            expected_slots.add(f"{H3_ONE_FRAME_CONTROL_INDICES_KEY}_int64")
    if {key for key in keys if key.startswith("one_frame_")} != expected_slots:
        return False
    other = {key for key in keys if key.startswith("latents_")} - video_keys - audio_keys
    if len(other) != len(controls):
        return False
    for index, key in enumerate(sorted(other)):
        if not key.startswith(f"latents_cond_{index:03d}_"):
            return False
        if expected_hw is not None:
            cond_match = re.fullmatch(rf"latents_cond_{index:03d}_(\d+)x(\d+)x(\d+)_.+", key)
            if cond_match is not None:
                _, cond_h, cond_w = (int(part) for part in cond_match.groups())
                if (cond_h, cond_w) != expected_hw:
                    return False
    return True


def _reference_keys(item: ItemInfo, args: argparse.Namespace, dtype: str) -> set[str]:
    assets = reference_assets(item)
    if not assets:
        return set()
    suffix = reference_key_suffix(
        args.reference_image_short_edge,
        args.reference_image_size_mode,
        args.reference_image_max_pixels,
        args.reference_video_short_edge,
        args.reference_video_max_pixels,
        args.reference_video_fps,
    )
    keys = {
        f"varlen_{H3_REFERENCE_KINDS_KEY}{suffix}_int64",
        f"varlen_{H3_REFERENCE_VIDEO_SHAPES_KEY}{suffix}_int64",
        f"varlen_{H3_REFERENCE_AUDIO_LENGTHS_KEY}{suffix}_int64",
        f"varlen_{H3_REFERENCE_VIDEO_ROWS_KEY}{suffix}_{dtype}",
        f"varlen_{H3_REFERENCE_AUDIO_ROWS_KEY}{suffix}_{dtype}",
    }
    if any(asset.modality is MediaModality.VIDEO and asset.metadata.get("aligned_to_target") for asset in assets):
        keys.add(f"varlen_{H3_REFERENCE_ALIGNED_KEY}{suffix}_bool")
    if any(asset.modality is MediaModality.VIDEO for asset in assets):
        keys.add(H3_REFERENCE_TEMPORAL_CONTRACT_KEY)
        if args.reference_video_fps:
            keys.add(f"varlen_{H3_REFERENCE_VIDEO_SOURCE_FPS_KEY}{suffix}_float64")
    return keys


def setup_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.description = "Cache MiniMax H3 latents with Musubi's dataset and cache pipeline"
    parser.add_argument(
        "--task",
        choices=("t2va", "i2va", "fl2va", "l2va", "ref2va", "ref2va_omni"),
        default="t2va",
        help="conditioning task used to interpret one-frame image controls",
    )
    parser.add_argument(
        "--audio_vae",
        type=Path,
        help="H3 audio VAE checkpoint or Comfy model directory (required whenever a target or reference includes audio)",
    )
    parser.add_argument(
        "--h3_video_vae_chunk_cache_dir",
        type=Path,
        default=None,
        help="Reuse video VAE moments for identical 17-frame clips and 5-frame tails in this directory",
    )
    parser.add_argument(
        "--h3_loss_mask_pooling",
        choices=("max", "average", "nearest"),
        default="max",
        help="reduce pixel masks to H3 latents with conservative max, smooth average, or nearest sampling",
    )
    parser.add_argument(
        "--reference_image_size_mode",
        choices=REFERENCE_IMAGE_SIZE_MODES,
        default="short_edge",
        help="Ref2VA image sizing: released short-edge preprocessing or target-bucket area matching",
    )
    parser.add_argument(
        "--reference_image_max_pixels",
        type=int,
        default=0,
        help="optional target-area reference pixel cap; 0 uses the target bucket area",
    )
    parser.add_argument(
        "--reference_image_short_edge",
        type=int,
        default=REFERENCE_IMAGE_SHORT_EDGE,
        help=(
            "scale every Ref2VA reference image so its short edge reaches this many pixels; lowering it shortens the "
            "reference rows the DiT attends to. A non-default value is recorded in the reference cache keys"
        ),
    )
    parser.add_argument(
        "--reference_video_short_edge",
        type=int,
        default=REFERENCE_VIDEO_SHORT_EDGE,
        help="Ref2VA reference-video short edge; lower values reduce reference rows and compute",
    )
    parser.add_argument(
        "--reference_video_max_pixels",
        type=int,
        default=REFERENCE_VIDEO_MAX_PIXELS,
        help="maximum pixels per Ref2VA reference-video frame after aspect-preserving resize",
    )
    parser.add_argument(
        "--reference_video_fps",
        type=float,
        default=REFERENCE_VIDEO_FPS,
        help=(
            "subsample every Ref2VA reference video to this many frames per source second so the whole clip "
            "conditions the model; 0 (default) keeps the released behaviour of truncating to the target length"
        ),
    )
    parser.add_argument(
        "--latent_cache_dtype",
        choices=("float32", "float16", "bfloat16"),
        default=None,
        help=(
            "dtype the latent caches are written at; defaults to --vae_dtype. bf16 reduces cache disk, "
            "read and host-to-device cost. The cache filename is unchanged, so recaching at another dtype "
            "replaces the previous cache"
        ),
    )
    parser.set_defaults(vae_dtype="float32")
    add_image_training_arguments(parser)
    return parser


def create_parser() -> argparse.ArgumentParser:
    return setup_parser(cache_latents.setup_parser_common())


def main(argv: Sequence[str] | None = None) -> None:
    parser = create_parser()
    args = parser.parse_args(argv)

    if args.disable_cudnn_backend:
        logger.info("Disabling cuDNN PyTorch backend.")
        torch.backends.cudnn.enabled = False

    device_name = args.device if args.device is not None else "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    logger.info("Load dataset config from %s", args.dataset_config)
    user_config = config_utils.load_user_config(args.dataset_config)
    dataset_group, dataset_adapter = create_h3_dataset_group(user_config, args)
    datasets = dataset_group.datasets

    if args.debug_mode is not None:
        cache_latents.show_datasets(datasets, args.debug_mode, args.console_width, args.console_back, args.console_num_images)
        return

    if dataset_adapter.requires_video and args.vae is None:
        parser.error("--vae is required for H3 visual targets or references")
    if dataset_adapter.requires_audio and args.audio_vae is None:
        parser.error("--audio_vae is required for H3 audio targets or references")

    cache_dir = args.h3_video_vae_chunk_cache_dir
    encoder = create_latent_encoder(
        video_vae=Path(args.vae) if args.vae is not None else None,
        audio_vae=args.audio_vae,
        device=str(device),
        dtype=args.vae_dtype or "float32",
        reference_image_short_edge=args.reference_image_short_edge,
        reference_image_size_mode=args.reference_image_size_mode,
        reference_image_max_pixels=args.reference_image_max_pixels,
        reference_video_short_edge=args.reference_video_short_edge,
        reference_video_max_pixels=args.reference_video_max_pixels,
        reference_video_fps=args.reference_video_fps,
        loss_mask_pooling=args.h3_loss_mask_pooling,
        cache_dtype=args.latent_cache_dtype,
        **({"video_vae_chunk_cache_dir": cache_dir} if cache_dir is not None else {}),
    )

    def encode(batch: list[ItemInfo]) -> None:
        attach_h3_media(batch, dataset_adapter)
        results = normalize_batch_tensors(encoder.encode_latents(batch), len(batch), "latent encoder")
        for item, tensors in zip(batch, results):
            if "video_loss_mask" in tensors:
                tensors[f"{H3_LOSS_MASK_POOLING_KEY}_int64"] = torch.tensor(
                    H3_LOSS_MASK_POOLING_CODES[args.h3_loss_mask_pooling], dtype=torch.long
                )
            save_latent_cache_minimax_h3(item, tensors)

    def existing_cache_valid(item: ItemInfo, path: str) -> bool:
        attach_h3_media((item,), dataset_adapter, decode_one_frame_controls=False)
        try:
            with safe_open(path, framework="pt", device="cpu") as handle:
                # One open per item: every fingerprint and key check below reads
                # this handle instead of re-opening the safetensors each time.
                metadata = handle.metadata() or {}
                keys = set(handle.keys())

                one_frame = bool(getattr(item, "h3_one_frame", False))
                if not _target_schema_matches(item, keys, one_frame):
                    return False
                expected = getattr(item, "h3_cache_metadata", {})
                requested_dtype = args.latent_cache_dtype or args.vae_dtype or "float32"
                refs = _reference_keys(item, args, requested_dtype)
                if {key for key in keys if key.startswith(("varlen_mmh3_reference_", "mmh3_reference_"))} != refs:
                    return False
                if H3_REFERENCE_TEMPORAL_CONTRACT_KEY in refs:
                    contract = handle.get_tensor(H3_REFERENCE_TEMPORAL_CONTRACT_KEY)
                    if (
                        contract.dtype is not torch.long
                        or contract.ndim != 0
                        or int(contract) != H3_REFERENCE_TEMPORAL_CONTRACT_VERSION
                    ):
                        return False
                for key, required in (
                    ("sample_fingerprint", args.h3_image_mode != "none"),
                    (TARGET_AUDIO_FINGERPRINT_KEY, TARGET_AUDIO_FINGERPRINT_KEY in expected),
                    (REFERENCE_FINGERPRINT_KEY, bool(refs)),
                    (H3_ONE_FRAME_CONTENT_FINGERPRINT_KEY, one_frame),
                    (H3_ONE_FRAME_LATENT_FINGERPRINT_KEY, one_frame),
                ):
                    if (key in metadata) != required or (required and metadata[key] != expected.get(key)):
                        return False
                if (metadata.get("h3_cache_format") == H3_ONE_FRAME_CACHE_FORMAT) != one_frame:
                    return False
                if one_frame:
                    target_slots = getattr(item, "h3_one_frame_target_indices", None)
                    if target_slots is not None:
                        slots_key = f"{H3_ONE_FRAME_TARGET_INDICES_KEY}_int64"
                        if tuple(int(value) for value in handle.get_tensor(slots_key)) != tuple(target_slots):
                            return False
                    else:
                        target_key = f"{H3_ONE_FRAME_TARGET_INDEX_KEY}_int64"
                        if int(handle.get_tensor(target_key)) != item.h3_one_frame_target_index:
                            return False
                    control_key = f"{H3_ONE_FRAME_CONTROL_INDICES_KEY}_int64"
                    controls = tuple(item.h3_one_frame_control_indices)
                    if controls and tuple(int(value) for value in handle.get_tensor(control_key)) != controls:
                        return False
                if any(
                    not key.endswith(f"_{requested_dtype}")
                    for key in keys
                    if key.startswith(("latents_", "varlen_mmh3_keyframe_video_rows"))
                ):
                    return False
                if "video_loss_mask" in keys:
                    key = f"{H3_LOSS_MASK_POOLING_KEY}_int64"
                    if int(handle.get_tensor(key)) != H3_LOSS_MASK_POOLING_CODES[args.h3_loss_mask_pooling]:
                        return False
                return True
        except (OSError, RuntimeError, ValueError):
            return False

    cache_latents.encode_datasets(
        datasets,
        encode,
        args,
        existing_cache_valid=existing_cache_valid,
    )


if __name__ == "__main__":
    main()
