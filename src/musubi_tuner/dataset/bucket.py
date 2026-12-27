from __future__ import annotations

import math
import os
import random
import re
from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from musubi_tuner.dataset.architectures import (
    ARCHITECTURE_FLUX_2_DEV,
    ARCHITECTURE_FLUX_2_KLEIN_4B,
    ARCHITECTURE_FLUX_2_KLEIN_9B,
    ARCHITECTURE_FLUX_KONTEXT,
    ARCHITECTURE_FRAMEPACK,
    ARCHITECTURE_HIDREAM_O1,
    ARCHITECTURE_HUNYUAN_VIDEO,
    ARCHITECTURE_HUNYUAN_VIDEO_1_5,
    ARCHITECTURE_IDEOGRAM4,
    ARCHITECTURE_KANDINSKY5,
    ARCHITECTURE_KREA2,
    ARCHITECTURE_MINIMAX_H3,
    ARCHITECTURE_QWEN_IMAGE,
    ARCHITECTURE_QWEN_IMAGE_EDIT,
    ARCHITECTURE_QWEN_IMAGE_LAYERED,
    ARCHITECTURE_WAN,
    ARCHITECTURE_Z_IMAGE,
)
from musubi_tuner.dataset.media_utils import divisible_by
from musubi_tuner.utils.model_utils import remove_dtype_suffix

if TYPE_CHECKING:
    from musubi_tuner.dataset.image_video_dataset import ItemInfo

import logging

logger = logging.getLogger(__name__)


class BucketSelector:
    RESOLUTION_STEPS_HUNYUAN = 16
    RESOLUTION_STEPS_WAN = 16
    RESOLUTION_STEPS_FRAMEPACK = 16
    RESOLUTION_STEPS_FLUX_KONTEXT = 16
    RESOLUTION_STEPS_FLUX_2 = 16
    RESOLUTION_STEPS_QWEN_IMAGE = 16
    RESOLUTION_STEPS_QWEN_IMAGE_EDIT = 16
    RESOLUTION_STEPS_KANDINSKY5 = 16
    RESOLUTION_STEPS_HUNYUAN_VIDEO_1_5 = 16
    RESOLUTION_STEPS_Z_IMAGE = 16
    RESOLUTION_STEPS_HIDREAM_O1 = 32  # pixel patch tokens require divisibility by PATCH_SIZE (32)
    RESOLUTION_STEPS_IDEOGRAM4 = 16
    RESOLUTION_STEPS_KREA2 = 16  # latent f8 (VAE compression 8) x patch 2 = align 16
    RESOLUTION_STEPS_MINIMAX_H3 = 32

    ARCHITECTURE_STEPS_MAP = {
        ARCHITECTURE_HUNYUAN_VIDEO: RESOLUTION_STEPS_HUNYUAN,
        ARCHITECTURE_WAN: RESOLUTION_STEPS_WAN,
        ARCHITECTURE_FRAMEPACK: RESOLUTION_STEPS_FRAMEPACK,
        ARCHITECTURE_FLUX_KONTEXT: RESOLUTION_STEPS_FLUX_KONTEXT,
        ARCHITECTURE_FLUX_2_DEV: RESOLUTION_STEPS_FLUX_2,
        ARCHITECTURE_FLUX_2_KLEIN_4B: RESOLUTION_STEPS_FLUX_2,
        ARCHITECTURE_FLUX_2_KLEIN_9B: RESOLUTION_STEPS_FLUX_2,
        ARCHITECTURE_QWEN_IMAGE: RESOLUTION_STEPS_QWEN_IMAGE,
        ARCHITECTURE_QWEN_IMAGE_EDIT: RESOLUTION_STEPS_QWEN_IMAGE_EDIT,
        ARCHITECTURE_QWEN_IMAGE_LAYERED: RESOLUTION_STEPS_QWEN_IMAGE,  # use same steps as Qwen-Image
        ARCHITECTURE_KANDINSKY5: RESOLUTION_STEPS_KANDINSKY5,
        ARCHITECTURE_HUNYUAN_VIDEO_1_5: RESOLUTION_STEPS_HUNYUAN_VIDEO_1_5,
        ARCHITECTURE_Z_IMAGE: RESOLUTION_STEPS_Z_IMAGE,
        ARCHITECTURE_HIDREAM_O1: RESOLUTION_STEPS_HIDREAM_O1,
        ARCHITECTURE_IDEOGRAM4: RESOLUTION_STEPS_IDEOGRAM4,
        ARCHITECTURE_KREA2: RESOLUTION_STEPS_KREA2,
        ARCHITECTURE_MINIMAX_H3: RESOLUTION_STEPS_MINIMAX_H3,
    }

    def __init__(
        self, resolution: Tuple[int, int], enable_bucket: bool = True, no_upscale: bool = False, architecture: str = "no_default"
    ):
        self.resolution = resolution
        self.bucket_area = resolution[0] * resolution[1]
        self.architecture = architecture

        if architecture in BucketSelector.ARCHITECTURE_STEPS_MAP:
            self.reso_steps = BucketSelector.ARCHITECTURE_STEPS_MAP[architecture]
        else:
            raise ValueError(f"Invalid architecture: {architecture}")

        if not enable_bucket:
            # only define one bucket
            self.bucket_resolutions = [resolution]
            self.no_upscale = False
        else:
            # prepare bucket resolution
            self.no_upscale = no_upscale
            sqrt_size = int(math.sqrt(self.bucket_area))
            min_size = divisible_by(sqrt_size // 2, self.reso_steps)
            self.bucket_resolutions = []
            for w in range(min_size, sqrt_size + self.reso_steps, self.reso_steps):
                h = divisible_by(self.bucket_area // w, self.reso_steps)
                self.bucket_resolutions.append((w, h))
                self.bucket_resolutions.append((h, w))

            self.bucket_resolutions = list(set(self.bucket_resolutions))
            self.bucket_resolutions.sort()

        # calculate aspect ratio to find the nearest resolution
        self.aspect_ratios = np.array([w / h for w, h in self.bucket_resolutions])

    def get_bucket_resolution(self, image_size: tuple[int, int]) -> tuple[int, int]:
        """
        return the bucket resolution for the given image size, (width, height)
        """
        area = image_size[0] * image_size[1]
        if self.no_upscale and area <= self.bucket_area:
            w, h = image_size
            w = divisible_by(w, self.reso_steps)
            h = divisible_by(h, self.reso_steps)
            return w, h

        aspect_ratio = image_size[0] / image_size[1]
        ar_errors = self.aspect_ratios - aspect_ratio
        bucket_id = np.abs(ar_errors).argmin()
        return self.bucket_resolutions[bucket_id]

    @classmethod
    def calculate_bucket_resolution(
        cls,
        image_size: tuple[int, int],
        resolution: tuple[int, int],
        reso_steps: Optional[int] = None,
        architecture: Optional[str] = None,
    ) -> tuple[int, int]:
        """
        Get the bucket resolution for the given image size, resolution and resolution steps.
        Return (width, height).
        """
        if reso_steps is None and architecture is None:
            raise ValueError("resolution steps or architecture must be provided")
        if reso_steps is None and architecture is not None:
            if architecture in BucketSelector.ARCHITECTURE_STEPS_MAP:
                reso_steps = BucketSelector.ARCHITECTURE_STEPS_MAP[architecture]
            else:
                raise ValueError(f"Invalid architecture: {architecture}")

        max_area = resolution[0] * resolution[1]
        width, height = image_size
        aspect_ratio = width / height
        bucket_width = int(math.sqrt(max_area * aspect_ratio))
        bucket_height = int(math.sqrt(max_area / aspect_ratio))
        bucket_width = divisible_by(bucket_width, reso_steps)
        bucket_height = divisible_by(bucket_height, reso_steps)

        # find appropriate resolutions
        best_resolution = None
        best_aspect_ratio_diff = float("inf")
        for i in range(-2, 3):
            w = bucket_width + i * reso_steps
            h = divisible_by(max_area // w, reso_steps)
            current_aspect_ratio_diff = abs((w / h) - aspect_ratio)
            if current_aspect_ratio_diff < best_aspect_ratio_diff:
                best_aspect_ratio_diff = current_aspect_ratio_diff
                best_resolution = (w, h)

        if best_resolution is not None:
            return best_resolution

        return bucket_width, bucket_height


def estimate_h3_bucket_tokens(bucket_reso: tuple[Any, ...]) -> Optional[int]:
    """Estimate packed H3 DiT token count (video + audio rows) for a bucket key."""
    if len(bucket_reso) < 2:
        return None
    try:
        width = int(bucket_reso[0])
        height = int(bucket_reso[1])
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    from musubi_tuner.minimax_h3.architecture import CANVAS_MULTIPLE, temporal_shape

    if width % CANVAS_MULTIPLE != 0 or height % CANVAS_MULTIPLE != 0:
        return None
    spatial_rows = (width // CANVAS_MULTIPLE) * (height // CANVAS_MULTIPLE)
    if len(bucket_reso) >= 3 and isinstance(bucket_reso[2], int) and not isinstance(bucket_reso[2], bool):
        frame_count = int(bucket_reso[2])
        if frame_count <= 1:
            return spatial_rows
        try:
            shape = temporal_shape(frame_count)
        except ValueError:
            return None
        return shape.video_latent_frames * spatial_rows + shape.audio_latent_frames
    return spatial_rows


class BucketBatchManager:
    def __init__(
        self, bucketed_item_info: dict[tuple[Any], list[ItemInfo]], batch_size: int, num_timestep_buckets: Optional[int] = None
    ):
        self.batch_size = batch_size
        self.buckets = bucketed_item_info
        self.bucket_resos = list(self.buckets.keys())
        self.bucket_resos.sort()
        self.num_timestep_buckets = num_timestep_buckets
        self.timestep_pool = None
        self.load_h3_dino_features = False
        self.h3_dino_model: str | None = None
        # item_key -> authored conditioning mask file, for --h3_mask_mode dataset.
        # Read here rather than cached: the mask is applied to the packed rows, so
        # the latents are identical with and without it and a re-cache is pointless.
        self.h3_conditioning_mask_paths: dict[str, str] = {}
        self._h3_conditioning_mask_cache: dict[tuple[str, tuple[int, ...]], torch.Tensor] = {}
        self._h3_degenerate_masks_warned: set[str] = set()
        # Batch key under which to list the item keys a batch was built from, or
        # None to emit nothing. A batch is otherwise identity-free, and H3's
        # rollout supervision has to pair a step with a teacher cache entry keyed
        # by item. The consumer passes the key name in, so nothing here imports an
        # architecture and no other batch schema changes.
        self.h3_item_keys_batch_key: Optional[str] = None

        # indices for enumerating batches. each batch is reso + batch_idx. reso is (width, height) or (width, height, frames)
        self.bucket_batch_indices: list[tuple[tuple[Any], int]] = []
        for bucket_reso in self.bucket_resos:
            bucket = self.buckets[bucket_reso]
            num_batches = math.ceil(len(bucket) / self.batch_size)
            for i in range(num_batches):
                self.bucket_batch_indices.append((bucket_reso, i))

        # do no shuffle here to avoid multiple datasets have different order
        # self.shuffle()

    def get_bucket_diagnostics(
        self,
        *,
        small_bucket_max_items: Optional[int] = None,
        max_files_per_bucket: int = 20,
        pack_tokens: Optional[int] = None,
        tokens_per_bucket_fn: Optional[Callable[[tuple[Any, ...]], Optional[int]]] = None,
    ) -> dict[str, Any]:
        """Return per-bucket fill ratios, file lists, smallest buckets, and optional packing utilization."""
        small_threshold = small_bucket_max_items if small_bucket_max_items is not None else max(self.batch_size, 2)
        token_fn = tokens_per_bucket_fn
        if token_fn is None and pack_tokens is not None:
            token_fn = estimate_h3_bucket_tokens

        bucket_rows: list[dict[str, Any]] = []
        total_items = 0
        total_unique_items = 0
        total_batches = 0
        underfilled_buckets = 0
        small_buckets = 0

        total_tokens = 0
        total_pack_capacity = 0
        unpaired_tail_clips = 0
        overflow_clips = 0
        max_clip_tokens: Optional[int] = None
        most_expensive_bucket: Optional[list[Any]] = None
        most_expensive_files: list[str] = []

        for bucket_reso in self.bucket_resos:
            bucket = self.buckets[bucket_reso]
            count = len(bucket)
            num_batches = math.ceil(count / self.batch_size) if count > 0 else 0
            tail_items = count % self.batch_size
            capacity = num_batches * self.batch_size
            fill_ratio = (count / capacity) if capacity > 0 else 1.0
            underfilled = (tail_items > 0) or (0 < count < self.batch_size)

            seen_files: list[str] = []
            seen_set: set[str] = set()
            for item in bucket:
                label = getattr(item, "item_key", "") or os.path.basename(getattr(item, "latent_cache_path", "") or "")
                if label and label not in seen_set:
                    seen_set.add(label)
                    seen_files.append(label)
            seen_files.sort()
            unique_count = len(seen_files) if seen_files else count
            shown_files = seen_files[: max(0, max_files_per_bucket)]
            truncated_files = max(0, len(seen_files) - len(shown_files))

            total_items += count
            total_unique_items += unique_count
            total_batches += num_batches
            if underfilled:
                underfilled_buckets += 1
            if unique_count < small_threshold or count < self.batch_size:
                small_buckets += 1

            row: dict[str, Any] = {
                "bucket": list(bucket_reso),
                "count": count,
                "unique_count": unique_count,
                "batch_size": self.batch_size,
                "num_batches": num_batches,
                "tail_items": tail_items,
                "fill_ratio": round(fill_ratio, 4),
                "underfilled": underfilled,
                "files": shown_files,
                "truncated_files": truncated_files,
            }

            est_tokens = token_fn(bucket_reso) if token_fn is not None else None
            if est_tokens is not None:
                row["estimated_tokens_per_clip"] = est_tokens
                row["batch_tokens"] = est_tokens * min(count, self.batch_size)
                row["tail_batch_tokens"] = est_tokens * tail_items if tail_items > 0 else row["batch_tokens"]
                bucket_total_tokens = est_tokens * count
                total_tokens += bucket_total_tokens
                if max_clip_tokens is None or est_tokens > max_clip_tokens:
                    max_clip_tokens = est_tokens
                    most_expensive_bucket = list(bucket_reso)
                    most_expensive_files = shown_files[:5]
                if self.batch_size > 1 and tail_items == 1:
                    unpaired_tail_clips += 1
                if pack_tokens is not None and pack_tokens > 0 and num_batches > 0:
                    bucket_pack_cap = num_batches * pack_tokens
                    total_pack_capacity += bucket_pack_cap
                    row["pack_utilization"] = round(bucket_total_tokens / bucket_pack_cap, 4)
                    if est_tokens > pack_tokens:
                        overflow_clips += count
                        row["overflow_clips"] = count
            bucket_rows.append(row)

        total_capacity = total_batches * self.batch_size
        overall_fill_ratio = (total_items / total_capacity) if total_capacity > 0 else 1.0
        smallest_buckets = sorted(
            bucket_rows,
            key=lambda entry: (entry["unique_count"], entry["count"], entry["fill_ratio"], tuple(str(v) for v in entry["bucket"])),
        )

        summary: dict[str, Any] = {
            "total_buckets": len(bucket_rows),
            "unique_shapes": len(bucket_rows),
            "total_items": total_items,
            "unique_items": total_unique_items,
            "total_batches": total_batches,
            "batch_size": self.batch_size,
            "underfilled_buckets": underfilled_buckets,
            "small_buckets": small_buckets,
            "overall_fill_ratio": round(overall_fill_ratio, 4),
        }
        if max_clip_tokens is not None:
            summary["total_tokens"] = total_tokens
            summary["max_clip_tokens"] = max_clip_tokens
            summary["most_expensive_bucket"] = most_expensive_bucket
            summary["most_expensive_files"] = most_expensive_files
            summary["unpaired_tail_clips"] = unpaired_tail_clips
        if pack_tokens is not None and pack_tokens > 0:
            summary["pack_tokens"] = pack_tokens
            summary["overall_pack_utilization"] = round(total_tokens / total_pack_capacity, 4) if total_pack_capacity > 0 else 0.0
            summary["overflow_clips"] = overflow_clips

        return {
            "buckets": bucket_rows,
            "smallest_buckets": smallest_buckets,
            "summary": summary,
        }

    def show_bucket_info(self):
        for bucket_reso in self.bucket_resos:
            bucket = self.buckets[bucket_reso]
            logger.info(f"bucket: {bucket_reso}, count: {len(bucket)}")

        logger.info(f"total batches: {len(self)}")
        diag = self.get_bucket_diagnostics(max_files_per_bucket=5)
        summary = diag["summary"]
        if summary["underfilled_buckets"] > 0 or (self.batch_size > 1 and summary["small_buckets"] > 0):
            logger.info(
                "bucket fill summary: overall_fill=%.1f%%, underfilled_buckets=%d/%d, small_buckets=%d",
                summary["overall_fill_ratio"] * 100.0,
                summary["underfilled_buckets"],
                summary["total_buckets"],
                summary["small_buckets"],
            )
            for row in diag["smallest_buckets"][:5]:
                if not row["underfilled"] and row["unique_count"] >= max(self.batch_size, 2):
                    continue
                files_preview = ", ".join(row["files"])
                if row["truncated_files"] > 0:
                    files_preview = f"{files_preview} (+{row['truncated_files']} more)"
                logger.info(
                    "  small/underfilled bucket %s: unique=%d count=%d fill=%.1f%% files=[%s]",
                    tuple(row["bucket"]),
                    row["unique_count"],
                    row["count"],
                    row["fill_ratio"] * 100.0,
                    files_preview,
                )

    def shuffle(self):
        # shuffle each bucket
        for bucket in self.buckets.values():
            random.shuffle(bucket)

        # shuffle the order of batches
        random.shuffle(self.bucket_batch_indices)

        if self.num_timestep_buckets is not None and self.num_timestep_buckets > 1:
            # prepare timesteps for each timestep buckets

            # 1. Calculate total number of timesteps needed for the entire epoch
            num_batches = len(self.bucket_batch_indices)
            total_timesteps_needed = num_batches * self.batch_size

            # 2. Generate a single large pool of stratified timesteps
            all_timesteps = []
            samples_per_bucket = math.ceil(total_timesteps_needed / self.num_timestep_buckets)

            for i in range(self.num_timestep_buckets):
                min_t = i / self.num_timestep_buckets
                max_t = (i + 1) / self.num_timestep_buckets
                for _ in range(samples_per_bucket):
                    all_timesteps.append(random.uniform(min_t, max_t))

            # 3. Shuffle the entire pool thoroughly
            random.shuffle(all_timesteps)

            # Trim the excess timesteps to match the exact number needed
            all_timesteps = all_timesteps[:total_timesteps_needed]

            # 4. Create the final timestep pool by chunking the shuffled list
            self.timestep_pool = []
            for i in range(num_batches):
                start_idx = i * self.batch_size
                end_idx = start_idx + self.batch_size
                self.timestep_pool.append(all_timesteps[start_idx:end_idx])
                # print(f"timestep pool {i}: {self.timestep_pool[-1]}")

    def __len__(self):
        return len(self.bucket_batch_indices)

    def _h3_conditioning_mask(self, item_info: "ItemInfo", sd: dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
        """Reduce this item's authored mask to the latent grid its cache carries.

        Returns ``None`` for an item the dataset gave no mask -- an audio-only
        target has no video latents to observe. The mask itself is static, so the
        reduction is memoised per (file, latent geometry).
        """
        mask_path = self.h3_conditioning_mask_paths.get(item_info.item_key)
        if mask_path is None:
            return None
        latents = next(
            (tensor for key, tensor in sd.items() if re.fullmatch(r"latents_\d+x\d+x\d+_.+", key)),
            None,
        )
        if latents is None:
            return None
        frames, height, width = (int(value) for value in latents.shape[-3:])
        bucket_size = (int(item_info.bucket_size[0]), int(item_info.bucket_size[1]))
        cache_key = (mask_path, (frames, height, width, *bucket_size))
        mask = self._h3_conditioning_mask_cache.get(cache_key)
        if mask is None:
            from musubi_tuner.minimax_h3.masking import conditioning_mask_to_latent, load_conditioning_mask

            mask = conditioning_mask_to_latent(
                load_conditioning_mask(mask_path),
                bucket_size=bucket_size,
                latent_frames=frames,
                latent_height=height,
                latent_width=width,
            )
            self._h3_conditioning_mask_cache[cache_key] = mask
            if item_info.item_key not in self._h3_degenerate_masks_warned and (bool(mask.all()) or not bool(mask.any())):
                self._h3_degenerate_masks_warned.add(item_info.item_key)
                observed = "every" if bool(mask.all()) else "no"
                logger.warning(
                    f"MiniMax H3 conditioning mask {mask_path} leaves {observed} latent cell observed for "
                    f"{item_info.item_key}; the step trains no inpainting on this item"
                )
        return mask

    def __getitem__(self, idx):
        bucket_reso, batch_idx = self.bucket_batch_indices[idx]
        bucket = self.buckets[bucket_reso]
        start = batch_idx * self.batch_size
        end = min(start + self.batch_size, len(bucket))

        batch_tensor_data = {}
        varlen_keys = set()
        for index, item_info in enumerate(bucket[start:end]):
            sd_latent = load_file(item_info.latent_cache_path)
            sd_te = load_file(item_info.text_encoder_output_cache_path)
            sd = {**sd_latent, **sd_te}
            if self.load_h3_dino_features and item_info.latent_cache_path.endswith("_mmh3.safetensors"):
                dino_path = item_info.latent_cache_path[: -len("_mmh3.safetensors")] + "_mmh3_dino.safetensors"
                if not os.path.isfile(dino_path):
                    raise FileNotFoundError(
                        f"MiniMax H3 CREPA DINO cache not found: {dino_path}. "
                        "Run minimax_h3_cache_dino_features.py before training with CREPA mode=dino."
                    )
                with safe_open(dino_path, framework="pt") as handle:
                    metadata = handle.metadata() or {}
                    if self.h3_dino_model is not None and metadata.get("dino_model") != self.h3_dino_model:
                        raise ValueError(
                            f"MiniMax H3 DINO cache {dino_path} was created for "
                            f"{metadata.get('dino_model', 'an unknown model')}, but CREPA requested {self.h3_dino_model}. "
                            "Re-run minimax_h3_cache_dino_features.py with the selected dino_model."
                        )
                    features = handle.get_tensor("h3_dino_features")
                latent_stat = os.stat(item_info.latent_cache_path)
                expected_identity = {
                    "latent_cache_size": str(latent_stat.st_size),
                    "latent_cache_mtime_ns": str(latent_stat.st_mtime_ns),
                }
                if any(metadata.get(key) != value for key, value in expected_identity.items()):
                    raise ValueError(
                        f"MiniMax H3 DINO cache {dino_path} does not match its latent cache. "
                        "Re-run minimax_h3_cache_dino_features.py after rebuilding or moving latent caches."
                    )
                expected_shape = tuple(int(metadata[key]) for key in ("frames", "patches", "channels") if key in metadata)
                if expected_shape and (len(expected_shape) != 3 or tuple(features.shape) != expected_shape):
                    raise ValueError(f"MiniMax H3 DINO cache metadata does not match its tensor shape: {dino_path}")
                sd["h3_dino_features_float16"] = features

            if self.h3_conditioning_mask_paths:
                from musubi_tuner.minimax_h3.masking import CONDITIONING_MASK_BATCH_KEY

                mask = self._h3_conditioning_mask(item_info, sd)
                if mask is not None:
                    sd[CONDITIONING_MASK_BATCH_KEY] = mask

            for key, value in sd.items():
                is_varlen_key = key.startswith("varlen_")  # varlen keys are not stacked
                content_key = key

                if is_varlen_key:
                    content_key = content_key.replace("varlen_", "")

                if content_key.endswith("_mask"):
                    pass
                else:
                    content_key = remove_dtype_suffix(content_key)  # remove dtype (handles e.g. float8_e4m3fn)
                    if content_key.startswith("latents_"):
                        content_key = content_key.rsplit("_", 1)[0]  # remove FxHxW

                # Optional cache fields may first appear anywhere in a short batch.
                if content_key not in batch_tensor_data:
                    batch_tensor_data[content_key] = [None] * (end - start)
                batch_tensor_data[content_key][index] = value

                if is_varlen_key:
                    varlen_keys.add(content_key)

        for key, values in batch_tensor_data.items():
            if key not in varlen_keys and all(isinstance(value, torch.Tensor) for value in values):
                batch_tensor_data[key] = torch.stack(values)

        if self.h3_item_keys_batch_key is not None:
            # One name per batch member, in the order the tensors above were
            # stacked, so slicing a batch item slices its key with it. The
            # windowed key, because `item_key` alone names the source clip and
            # several cached windows of one clip would then share a name.
            batch_tensor_data[self.h3_item_keys_batch_key] = [
                getattr(item_info, "windowed_item_key", item_info.item_key) for item_info in bucket[start:end]
            ]

        if self.timestep_pool is not None:
            batch_tensor_data["timesteps"] = self.timestep_pool[idx][: end - start]  # use the pre-generated timesteps
        else:
            batch_tensor_data["timesteps"] = None

        return batch_tensor_data
