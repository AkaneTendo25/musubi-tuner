from __future__ import annotations

import gc
import json
import logging
import math
import os
import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors import safe_open

from musubi_tuner.minimax_h3.architecture import (
    AUDIO_FLOW_SHIFT,
    AUDIO_LATENT_CHANNELS,
    IMAGE_FRAME_COUNT,
    VIDEO_DIT_PATCH_SIZE,
    VIDEO_FLOW_SHIFT,
    VIDEO_LATENT_CHANNELS,
    temporal_shape,
)
from musubi_tuner.minimax_h3.audio import (
    audio_valid_mask_to_latent_mask,
    load_audio_asset,
    target_audio_processing_spec,
)
from musubi_tuner.minimax_h3.backend import H3PairedConditioningUnsupportedError
from musubi_tuner.minimax_h3.cache import (
    H3_ALIGNED_GUIDE_COUNT_KEY,
    H3_AUDIO_LATENTS_KEY,
    H3_AUDIO_LOSS_MASK_KEY,
    H3_CONDITIONING_TASK_IDS,
    H3_CONDITIONING_TASK_KEY,
    H3_DOP_TEXT_HIDDEN_KEY,
    H3_DOP_TEXT_TOKEN_TAGS_KEY,
    H3_EMPTY_CONDITIONING_VERSION,
    H3_EMPTY_CONDITIONING_VERSION_KEY,
    H3_EMPTY_TEXT_HIDDEN_KEY,
    H3_EMPTY_TEXT_TOKEN_TAGS_KEY,
    TEXT_DIM,
    H3_KEYFRAME_VIDEO_ROWS_KEY,
    H3_KEYFRAME_VISUAL_LAST,
    H3_KEYFRAME_VISUALS_KEY,
    H3_MAX_CAPTION_TOKENS_KEY,
    H3_ONE_FRAME_CONTROL_INDICES_KEY,
    H3_ONE_FRAME_TARGET_INDEX_KEY,
    H3_ONE_FRAME_TARGET_INDICES_KEY,
    H3_QWEN_CONTROL_VISUALS_KEY,
    H3_REFERENCE_ALIGNED_KEY,
    H3_REFERENCE_AUDIO_LENGTHS_KEY,
    H3_REFERENCE_AUDIO_ROWS_KEY,
    H3_REFERENCE_IMAGE_MAX_PIXELS_KEY,
    H3_REFERENCE_IMAGE_SHORT_EDGE_KEY,
    H3_REFERENCE_IMAGE_SIZE_MODE_KEY,
    H3_REFERENCE_KINDS_KEY,
    H3_REFERENCE_ROUTE_KEY,
    H3_REFERENCE_TEMPORAL_CONTRACT_KEY,
    H3_REFERENCE_TEMPORAL_CONTRACT_VERSION,
    H3_REFERENCE_VIDEO_FPS_KEY,
    H3_REFERENCE_VIDEO_MAX_PIXELS_KEY,
    H3_REFERENCE_VIDEO_ROWS_KEY,
    H3_REFERENCE_VIDEO_SHAPES_KEY,
    H3_REFERENCE_VIDEO_SOURCE_FPS_KEY,
    H3_REFERENCE_VIDEO_SHORT_EDGE_KEY,
    H3_TEXT_HIDDEN_KEY,
    H3_TEXT_TOKEN_TAGS_KEY,
    H3_TEXT_VISUAL_MAX_PIXELS_KEY,
    H3_TEXT_VISUAL_MAX_TOKENS_KEY,
    H3_VIDEO_GEOMETRY_KEY,
    format_keyframe_visuals,
    qwen_control_dropout_key,
    reference_key_suffix,
    reference_variant_key,
)
from musubi_tuner.minimax_h3.component_loader import (
    load_audio_vae_decoder,
    load_audio_vae_encoder,
    load_video_vae_decoder,
    load_video_vae_encoder,
)
from musubi_tuner.minimax_h3.inference import (
    CANVAS_MULTIPLE,
    VIDEO_SPATIAL_COMPRESSION,
    H3EncodedReferences,
    H3NullGuidance,
    _validate_sampler_options,
    count_model_evaluations,
    decode_latents_sequentially,
    denoise_fl2va,
    denoise_ref2va,
    encode_guide_media,
    encode_keyframe_images,
    encode_reference_media,
    prepare_keyframe_image,
    resolve_canvas_size,
    save_av_mp4,
)
from musubi_tuner.minimax_h3.media import MediaAsset, MediaModality
from musubi_tuner.minimax_h3.model import MiniMaxH3TokenTag
from musubi_tuner.minimax_h3.sparse_attention import H3ReferenceSparseLayout
from musubi_tuner.minimax_h3.one_frame import (
    H3_REFERENCE_ROUTE_IDS,
    route_keeps_dit_rows,
    route_presents_qwen_images,
    target_slot_output_paths,
    validate_reference_route,
)
from musubi_tuner.minimax_h3.ref_token_compress import RefVisualCompression, compress_ref2va
from musubi_tuner.minimax_h3.packing import (
    AUDIO_CHANNELS,
    MiniMaxH3GuideGeometry,
    MiniMaxH3ReferenceGeometry,
    build_ref2va_packed_sequence,
    build_row_timesteps,
    build_t2va_packed_sequence,
    pack_audio_latents,
    patchify_video_latents,
    permute_packed_sequence,
    reference_time_span,
    unpack_audio_tokens,
    unpatchify_video_tokens,
)
from musubi_tuner.minimax_h3.references import (
    REFERENCE_IMAGE_SHORT_EDGE,
    REFERENCE_IMAGE_SIZE_MODE,
    REFERENCE_VIDEO_FPS,
    REFERENCE_VIDEO_MAX_PIXELS,
    REFERENCE_VIDEO_SHORT_EDGE,
    H3PreparedReference,
    H3ReferenceKind,
    prepare_references,
    reference_assets,
    reference_variant_kind,
    reference_video_rope_stride,
    trim_reference_frames,
)
from musubi_tuner.minimax_h3.request import H3GenerationRequest, ReferenceKind, ReferenceRole
from musubi_tuner.minimax_h3.training import H3FusedArm, H3ModelPrediction, H3TrainingMode
from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig
from musubi_tuner.utils.device_utils import clean_memory_on_device
from musubi_tuner.utils.model_utils import dtype_to_str, str_to_dtype

logger = logging.getLogger(__name__)

# Transient trainer inputs for the opt-in self-reference teacher. They are never
# written to the latent cache: the reference is the current clean target crop.
H3_TEACHER_REFERENCE_VIDEO_KEY = "mmh3_teacher_reference_video"
H3_TEACHER_REFERENCE_AUDIO_KEY = "mmh3_teacher_reference_audio"


def _add_condition_video_noise(rows: torch.Tensor, *, original_shape=None) -> torch.Tensor:
    # Preserve the RNG stream for subsequent guides when references shrink.
    noise = torch.randn(original_shape or rows.shape, device=rows.device, dtype=torch.float32)
    if original_shape is not None:
        noise = noise[: rows.shape[0]]
    return (0.999 * rows.float() + 0.001 * noise).to(dtype=rows.dtype)


def _round_to(value: float, multiple: int) -> int:
    """Nearest size that is a whole number of ``multiple``, never below one unit."""
    return max(multiple, int(round(value / multiple)) * multiple)


def _validate_inference_lora_metadata(
    path: Path,
    mode: str,
    reference_image_short_edge: int,
    reference_image_size_mode: str = REFERENCE_IMAGE_SIZE_MODE,
    reference_image_max_pixels: int = 0,
    reference_video_short_edge: int = REFERENCE_VIDEO_SHORT_EDGE,
    reference_video_max_pixels: int = REFERENCE_VIDEO_MAX_PIXELS,
    text_visual_max_pixels: int = 0,
    text_visual_max_tokens: int = 0,
) -> None:
    with safe_open(path, framework="pt") as handle:
        metadata = handle.metadata() or {}
    trained_mode = metadata.get("ss_h3_training_mode")
    saved_reference_size = metadata.get("ss_h3_reference_image_short_edge")
    saved_size_mode = metadata.get("ss_h3_reference_image_size_mode", REFERENCE_IMAGE_SIZE_MODE)
    try:
        saved_max_pixels = int(metadata.get("ss_h3_reference_image_max_pixels", "0"))
    except ValueError as exc:
        raise ValueError(f"invalid ss_h3_reference_image_max_pixels metadata in {path}") from exc
    try:
        saved_text_visual_max_pixels = int(metadata.get("ss_h3_text_visual_max_pixels", "0"))
    except ValueError as exc:
        raise ValueError(f"invalid ss_h3_text_visual_max_pixels metadata in {path}") from exc
    try:
        saved_text_visual_max_tokens = int(metadata.get("ss_h3_text_visual_max_tokens", "0"))
    except ValueError as exc:
        raise ValueError(f"invalid ss_h3_text_visual_max_tokens metadata in {path}") from exc
    try:
        saved_video_short_edge = int(metadata.get("ss_h3_reference_video_short_edge", str(REFERENCE_VIDEO_SHORT_EDGE)))
        saved_video_max_pixels = int(metadata.get("ss_h3_reference_video_max_pixels", str(REFERENCE_VIDEO_MAX_PIXELS)))
    except ValueError as exc:
        raise ValueError(f"invalid H3 reference-video sizing metadata in {path}") from exc
    if trained_mode in {"ref2va", "ref2va_omni"} and saved_reference_size is not None:
        try:
            saved_reference_size_int = int(saved_reference_size)
        except ValueError as exc:
            raise ValueError(f"invalid ss_h3_reference_image_short_edge metadata in {path}") from exc
        if mode in {"ref2va", "ref2va_omni"} and saved_reference_size_int != reference_image_short_edge:
            raise ValueError(
                f"H3 LoRA {path} was trained with reference_image_short_edge={saved_reference_size_int}, "
                f"but inference requested {reference_image_short_edge}"
            )
    if trained_mode in {"ref2va", "ref2va_omni"} and mode in {"ref2va", "ref2va_omni"}:
        if saved_size_mode != reference_image_size_mode or saved_max_pixels != reference_image_max_pixels:
            raise ValueError(
                f"H3 LoRA {path} was trained with reference sizing {saved_size_mode}/{saved_max_pixels}, "
                f"but inference requested {reference_image_size_mode}/{reference_image_max_pixels}"
            )
        if saved_text_visual_max_pixels != text_visual_max_pixels:
            raise ValueError(
                f"H3 LoRA {path} was trained with h3_text_visual_max_pixels={saved_text_visual_max_pixels}, "
                f"but inference requested {text_visual_max_pixels}"
            )
        if saved_text_visual_max_tokens != text_visual_max_tokens:
            raise ValueError(
                f"H3 LoRA {path} was trained with h3_text_visual_max_tokens={saved_text_visual_max_tokens}, "
                f"but inference requested {text_visual_max_tokens}"
            )
        if saved_video_short_edge != reference_video_short_edge or saved_video_max_pixels != reference_video_max_pixels:
            raise ValueError(
                f"H3 LoRA {path} was trained with reference-video sizing "
                f"{saved_video_short_edge}/{saved_video_max_pixels}, but inference requested "
                f"{reference_video_short_edge}/{reference_video_max_pixels}"
            )
    adaln_rank = metadata.get("ss_h3_adaln_rank")
    if adaln_rank not in {None, "full"}:
        logger.warning(
            "H3 LoRA %s was trained against a rank-%s frozen AdaLN approximation; inference uses the selected "
            "checkpoint's AdaLN projections, so verify output fidelity against the training setup",
            path,
            adaln_rank,
        )


def warn_target_slot_metadata(path: Path, request: H3GenerationRequest) -> list[str]:
    """Warn when a LoRA's recorded target slots, noise coupling, or route differ from the request.

    Returns the warnings so callers and tests can inspect them. An absent layout
    means the LoRA was trained without target slots, an absent coupling means
    ``independent``, and an absent route ``dual``. Slot layouts are compared in
    both directions, and the coupling whenever either side uses slots.
    """
    with safe_open(path, framework="pt") as handle:
        metadata = handle.metadata() or {}
    warnings = []
    trained_route = metadata.get("ss_h3_reference_route", "dual")
    if trained_route != request.reference_route:
        warnings.append(f"reference route {trained_route}, inference uses {request.reference_route}")
    if any(ref.kind is ReferenceKind.VIDEO and ref.role is ReferenceRole.REFERENCE for ref in request.references):
        trained_stride = metadata.get("ss_h3_reference_video_stride_rope", "False").lower() in {"true", "1", "yes"}
        if trained_stride != request.reference_video_stride_rope:
            warnings.append(
                f"reference-video source-time RoPE {trained_stride}, inference uses {request.reference_video_stride_rope}"
            )
        trained_fps = metadata.get("ss_h3_reference_video_fps")
        if trained_fps is not None:
            try:
                fps_differs = float(trained_fps) != request.reference_video_fps
            except ValueError:
                fps_differs = True
            if fps_differs:
                warnings.append(f"reference-video FPS {trained_fps}, inference uses {request.reference_video_fps}")
    no_slots = "no target slots"
    trained_layouts = [layout for layout in metadata.get("ss_h3_target_indices", "").split(",") if layout]
    trained_counts = {count for count in metadata.get("ss_h3_target_slots", "").split(",") if count}
    trained_uses_slots = bool(trained_layouts or trained_counts)
    requested = request.one_frame_target_indices
    requested_layout = ";".join(str(value) for value in requested) if requested is not None else no_slots
    trained_description = ", ".join(trained_layouts or sorted(trained_counts)) if trained_uses_slots else no_slots
    if requested is None or not trained_uses_slots:
        if trained_uses_slots != (requested is not None):
            warnings.append(f"target slots {trained_description}, inference uses {requested_layout}")
    else:
        if trained_counts and str(len(requested)) not in trained_counts:
            warnings.append(f"{', '.join(sorted(trained_counts))} target slot(s), inference uses {len(requested)}")
        if trained_layouts and requested_layout not in trained_layouts:
            warnings.append(f"target slot indices {trained_description}, inference uses {requested_layout}")
    if trained_uses_slots or requested is not None:
        trained_coupling = metadata.get("ss_h3_target_noise_coupling", "independent")
        if trained_coupling != request.target_noise_coupling:
            warnings.append(f"target noise coupling {trained_coupling}, inference uses {request.target_noise_coupling}")
    for message in warnings:
        logger.warning("H3 LoRA %s was trained with %s", path, message)
    return warnings


def create_latent_encoder(
    *,
    video_vae: Path | None,
    audio_vae: Path | None,
    device: str | None,
    dtype: str,
    reference_image_short_edge: int = REFERENCE_IMAGE_SHORT_EDGE,
    reference_image_size_mode: str = REFERENCE_IMAGE_SIZE_MODE,
    reference_image_max_pixels: int = 0,
    reference_video_short_edge: int = REFERENCE_VIDEO_SHORT_EDGE,
    reference_video_max_pixels: int = REFERENCE_VIDEO_MAX_PIXELS,
    reference_video_fps: float = REFERENCE_VIDEO_FPS,
    loss_mask_pooling: str = "max",
    cache_dtype: str | None = None,
    video_vae_chunk_cache_dir: Path | None = None,
):
    """Load the released video VAE and the optional target/reference audio VAE."""
    target_device = torch.device(device or "cpu")
    # The VAE retains its checkpoint dtype; cache_dtype overrides the stored
    # latent dtype, which is recorded in each cache key.
    output_dtype = str_to_dtype(cache_dtype) if cache_dtype is not None else str_to_dtype(dtype)
    video_encoder = load_video_vae_encoder(video_vae, target_device) if video_vae is not None else None
    audio_encoder = load_audio_vae_encoder(audio_vae, target_device) if audio_vae is not None else None
    return _NativeLatentEncoder(
        video_encoder,
        audio_encoder,
        output_dtype,
        reference_image_short_edge,
        reference_image_size_mode,
        reference_image_max_pixels,
        reference_video_short_edge,
        reference_video_max_pixels,
        reference_video_fps,
        loss_mask_pooling=loss_mask_pooling,
        **({"video_vae_chunk_cache_dir": video_vae_chunk_cache_dir} if video_vae_chunk_cache_dir is not None else {}),
    )


def create_conditioning_encoder(
    *,
    text_encoder: Path,
    tokenizer: Path,
    task: Literal["t2va", "i2va", "fl2va", "l2va", "ref2va", "ref2va_omni"],
    device: str | None,
    dtype: str,
    quantization: Literal["none", "int8", "nf4", "nvfp4", "nvfp4_awq"] = "none",
    blocks_to_stream: int = 0,
    nvfp4_scaled_mm: bool = False,
    reference_image_short_edge: int = REFERENCE_IMAGE_SHORT_EDGE,
    reference_image_size_mode: str = REFERENCE_IMAGE_SIZE_MODE,
    reference_image_max_pixels: int = 0,
    reference_video_short_edge: int = REFERENCE_VIDEO_SHORT_EDGE,
    reference_video_max_pixels: int = REFERENCE_VIDEO_MAX_PIXELS,
    reference_video_fps: float = REFERENCE_VIDEO_FPS,
    text_visual_max_pixels: int = 0,
    max_caption_tokens: int = 0,
    keyframe_visuals: tuple[int, ...] = (),
    reference_route: str = "dual",
    text_visual_max_tokens: int = 0,
):
    """Load the released understanding encoder and adapt its hidden-state output to Musubi."""
    from musubi_tuner.minimax_h3.conditioning import MiniMaxH3ConditioningEncoder, load_text_conditioner

    output_dtype = str_to_dtype(dtype)
    processor, model = load_text_conditioner(
        text_encoder,
        tokenizer,
        device=device or "cpu",
        dtype=output_dtype,
        quantization=quantization,
        blocks_to_stream=blocks_to_stream,
        nvfp4_scaled_mm=nvfp4_scaled_mm,
    )
    return MiniMaxH3ConditioningEncoder(
        processor,
        model,
        output_dtype,
        task,
        reference_image_short_edge=reference_image_short_edge,
        text_visual_max_pixels=text_visual_max_pixels,
        text_visual_max_tokens=text_visual_max_tokens,
        reference_image_size_mode=reference_image_size_mode,
        reference_image_max_pixels=reference_image_max_pixels,
        reference_video_short_edge=reference_video_short_edge,
        reference_video_max_pixels=reference_video_max_pixels,
        reference_video_fps=reference_video_fps,
        max_caption_tokens=max_caption_tokens,
        keyframe_visuals=keyframe_visuals,
        **({} if reference_route == "dual" else {"reference_route": reference_route}),
    )


def create_generator(
    *,
    model: Path,
    text_encoder: Path,
    tokenizer: Path,
    video_vae: Path,
    audio_vae: Path | None,
    device: str | None,
    dtype: str,
    request: H3GenerationRequest,
    num_inference_steps: int = 20,
    sampler: str = "euler",
    base_schedule: str = "linear",
    video_shift: float = VIDEO_FLOW_SHIFT,
    audio_shift: float = AUDIO_FLOW_SHIFT,
    sde_eta: float = 0.0,
    res_c2: float = 0.5,
    height: int | None = None,
    width: int | None = None,
    fp8_scaled: bool = False,
    int8_convrot: bool = False,
    adaln_rank: int | None = None,
    text_encoder_quantization: Literal["none", "int8", "nf4", "nvfp4", "nvfp4_awq"] = "none",
    text_encoder_blocks_to_stream: int = 0,
    text_encoder_nvfp4_scaled_mm: bool = False,
    blocks_to_swap: int = 0,
    block_swap_h2d_only: bool = False,
    block_swap_ring_size: int = 2,
    block_swap_granularity: Literal["block", "layer"] = "block",
    use_pinned_memory_for_block_swap: bool = False,
    lora_weights: tuple[Path, ...] = (),
    lora_multipliers: tuple[float, ...] = (),
    learned_contexts: tuple[Path, ...] = (),
    learned_context_multipliers: tuple[float, ...] = (),
    learned_context_composition: str = "prepend",
    first_pass_scale: float = 0.0,
    first_pass_steps: int = 0,
    second_pass_strength: float = 0.5,
    first_pass_lora: bool = False,
    null_guidance_scale: float = 0.0,
    latent_upscaler: Path | None = None,
    latent_upscale_scale: float = 1.0,
    compile_model: bool = False,
    compile_backend: str = "inductor",
    compile_mode: str = "max-autotune-no-cudagraphs",
    compile_dynamic: str | None = None,
    compile_fullgraph: bool = False,
    compile_cache_size_limit: int | None = None,
    compile_auto_cache_size_limit: bool = False,
    compile_fallback_to_eager: bool = False,
    inductor_config: tuple[str, ...] = (),
    fused_qk_norm_rope: bool = False,
    reference_image_short_edge: int = REFERENCE_IMAGE_SHORT_EDGE,
    reference_image_size_mode: str = REFERENCE_IMAGE_SIZE_MODE,
    reference_image_max_pixels: int = 0,
    reference_video_short_edge: int = REFERENCE_VIDEO_SHORT_EDGE,
    reference_video_max_pixels: int = REFERENCE_VIDEO_MAX_PIXELS,
    text_visual_max_pixels: int = 0,
    text_visual_max_tokens: int = 0,
    ref_compression: RefVisualCompression | None = None,
):
    """Create a sequentially-loaded native FL2VA or Ref2VA generator."""
    del adaln_rank  # AdaLN pruning is a training-time approximation; inference loads the checkpoint as stored.
    if dtype != "bfloat16":
        raise ValueError("MiniMax H3 native generation requires bfloat16 transformer compute")
    return _NativeGenerator(
        model=model,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        video_vae=video_vae,
        audio_vae=audio_vae,
        device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")),
        num_inference_steps=num_inference_steps,
        sampler=sampler,
        base_schedule=base_schedule,
        video_shift=video_shift,
        audio_shift=audio_shift,
        sde_eta=sde_eta,
        res_c2=res_c2,
        height=height,
        width=width,
        fp8_scaled=fp8_scaled,
        int8_convrot=int8_convrot,
        text_encoder_quantization=text_encoder_quantization,
        text_encoder_blocks_to_stream=text_encoder_blocks_to_stream,
        text_encoder_nvfp4_scaled_mm=text_encoder_nvfp4_scaled_mm,
        blocks_to_swap=blocks_to_swap,
        block_swap_h2d_only=block_swap_h2d_only,
        block_swap_ring_size=block_swap_ring_size,
        block_swap_granularity=block_swap_granularity,
        use_pinned_memory_for_block_swap=use_pinned_memory_for_block_swap,
        lora_weights=lora_weights,
        lora_multipliers=lora_multipliers,
        learned_contexts=learned_contexts,
        learned_context_multipliers=learned_context_multipliers,
        learned_context_composition=learned_context_composition,
        first_pass_scale=first_pass_scale,
        first_pass_steps=first_pass_steps,
        second_pass_strength=second_pass_strength,
        first_pass_lora=first_pass_lora,
        null_guidance_scale=null_guidance_scale,
        latent_upscaler=latent_upscaler,
        latent_upscale_scale=latent_upscale_scale,
        compile_model=compile_model,
        compile_backend=compile_backend,
        compile_mode=compile_mode,
        compile_dynamic=compile_dynamic,
        compile_fullgraph=compile_fullgraph,
        compile_cache_size_limit=compile_cache_size_limit,
        compile_auto_cache_size_limit=compile_auto_cache_size_limit,
        compile_fallback_to_eager=compile_fallback_to_eager,
        inductor_config=inductor_config,
        fused_qk_norm_rope=fused_qk_norm_rope,
        mode="ref2va" if request.mode == "reference" else "fl2va",
        reference_image_short_edge=reference_image_short_edge,
        reference_image_size_mode=reference_image_size_mode,
        reference_image_max_pixels=reference_image_max_pixels,
        reference_video_short_edge=reference_video_short_edge,
        reference_video_max_pixels=reference_video_max_pixels,
        text_visual_max_pixels=text_visual_max_pixels,
        text_visual_max_tokens=text_visual_max_tokens,
        ref_compression=ref_compression,
    )


class _NativeGenerator:
    ref_compression: RefVisualCompression | None = None

    def __init__(
        self,
        *,
        model: Path,
        text_encoder: Path,
        tokenizer: Path,
        video_vae: Path,
        audio_vae: Path | None,
        device: torch.device,
        num_inference_steps: int,
        sampler: str = "euler",
        base_schedule: str = "linear",
        video_shift: float = VIDEO_FLOW_SHIFT,
        audio_shift: float = AUDIO_FLOW_SHIFT,
        sde_eta: float = 0.0,
        res_c2: float = 0.5,
        height: int | None,
        width: int | None,
        fp8_scaled: bool,
        int8_convrot: bool,
        text_encoder_quantization: Literal["none", "int8", "nf4", "nvfp4", "nvfp4_awq"],
        blocks_to_swap: int,
        block_swap_h2d_only: bool,
        block_swap_ring_size: int,
        block_swap_granularity: Literal["block", "layer"],
        use_pinned_memory_for_block_swap: bool,
        lora_weights: tuple[Path, ...],
        lora_multipliers: tuple[float, ...],
        compile_model: bool,
        compile_backend: str,
        compile_mode: str,
        compile_dynamic: str | None,
        compile_fullgraph: bool,
        compile_cache_size_limit: int | None,
        compile_auto_cache_size_limit: bool,
        compile_fallback_to_eager: bool,
        inductor_config: tuple[str, ...],
        fused_qk_norm_rope: bool,
        mode: H3TrainingMode,
        learned_contexts: tuple[Path, ...] = (),
        learned_context_multipliers: tuple[float, ...] = (),
        learned_context_composition: str = "prepend",
        text_encoder_blocks_to_stream: int = 0,
        text_encoder_nvfp4_scaled_mm: bool = False,
        reference_image_short_edge: int = REFERENCE_IMAGE_SHORT_EDGE,
        reference_image_size_mode: str = REFERENCE_IMAGE_SIZE_MODE,
        reference_image_max_pixels: int = 0,
        reference_video_short_edge: int = REFERENCE_VIDEO_SHORT_EDGE,
        reference_video_max_pixels: int = REFERENCE_VIDEO_MAX_PIXELS,
        text_visual_max_pixels: int = 0,
        text_visual_max_tokens: int = 0,
        ref_compression: RefVisualCompression | None = None,
        first_pass_scale: float = 0.0,
        first_pass_steps: int = 0,
        second_pass_strength: float = 0.5,
        first_pass_lora: bool = False,
        null_guidance_scale: float = 0.0,
        latent_upscaler: Path | None = None,
        latent_upscale_scale: float = 1.0,
    ) -> None:
        _validate_sampler_options(
            sampler=sampler,
            base_schedule=base_schedule,
            sde_eta=sde_eta,
            res_c2=res_c2,
            video_shift=video_shift,
            audio_shift=audio_shift,
        )
        if mode == "ref2va" and (
            sampler != "euler"
            or base_schedule != "linear"
            or video_shift != VIDEO_FLOW_SHIFT
            or audio_shift != AUDIO_FLOW_SHIFT
            or sde_eta != 0.0
            or res_c2 != 0.5
        ):
            raise ValueError(
                "MiniMax H3 Ref2VA generation currently supports only the euler sampler with a linear base schedule "
                "and released video/audio flow shifts"
            )
        self.model = Path(model)
        self.text_encoder = Path(text_encoder)
        self.tokenizer = Path(tokenizer)
        self.video_vae = Path(video_vae)
        self.audio_vae = Path(audio_vae) if audio_vae is not None else None
        self.device = device
        self.num_inference_steps = num_inference_steps
        self.sampler = sampler
        self.base_schedule = base_schedule
        self.video_shift = video_shift
        self.audio_shift = audio_shift
        self.sde_eta = sde_eta
        self.res_c2 = res_c2
        # A second pass costs a whole canvas of denoising, so it stays off unless
        # a scale is given. Speed adapters are the reason it exists: the first
        # pass settles motion without one, the second sharpens with one.
        self.first_pass_scale = first_pass_scale
        self.first_pass_steps = first_pass_steps
        self.second_pass_strength = second_pass_strength
        self.first_pass_lora = first_pass_lora
        self.null_guidance_scale = float(null_guidance_scale or 0.0)
        self._null_conditioning = None
        self.latent_upscaler = Path(latent_upscaler) if latent_upscaler else None
        self.latent_upscale_scale = latent_upscale_scale
        if (height is None) != (width is None):
            raise ValueError("MiniMax H3 height and width must be provided together")
        self.height = height
        self.width = width
        self.fp8_scaled = fp8_scaled
        self.int8_convrot = int8_convrot
        self.text_encoder_quantization = text_encoder_quantization
        self.text_encoder_blocks_to_stream = text_encoder_blocks_to_stream
        self.text_encoder_nvfp4_scaled_mm = text_encoder_nvfp4_scaled_mm
        self.blocks_to_swap = blocks_to_swap
        self.block_swap_h2d_only = block_swap_h2d_only
        self.block_swap_ring_size = block_swap_ring_size
        self.block_swap_granularity = block_swap_granularity
        self.use_pinned_memory_for_block_swap = use_pinned_memory_for_block_swap
        self.lora_weights = tuple(Path(path) for path in lora_weights)
        self.lora_multipliers = lora_multipliers
        from musubi_tuner.minimax_h3.learned_context import load_learned_context_sequence

        self.learned_context = load_learned_context_sequence(learned_contexts, learned_context_multipliers)
        if learned_context_composition not in {"prepend", "replace"}:
            raise ValueError("H3 learned-context composition must be prepend or replace")
        self.learned_context_composition = learned_context_composition
        self.compile_model = compile_model
        self.compile_options = SimpleNamespace(
            compile_backend=compile_backend,
            compile_mode=compile_mode,
            compile_dynamic=compile_dynamic,
            compile_fullgraph=compile_fullgraph,
            compile_cache_size_limit=compile_cache_size_limit,
            compile_auto_cache_size_limit=compile_auto_cache_size_limit,
            compile_fallback_to_eager=compile_fallback_to_eager,
            inductor_config=inductor_config,
        )
        self.fused_qk_norm_rope = fused_qk_norm_rope
        self.reference_image_short_edge = reference_image_short_edge
        self.reference_image_size_mode = reference_image_size_mode
        self.reference_image_max_pixels = reference_image_max_pixels
        self.reference_video_short_edge = reference_video_short_edge
        self.reference_video_max_pixels = reference_video_max_pixels
        self.text_visual_max_pixels = text_visual_max_pixels
        self.ref_compression = ref_compression
        self.text_visual_max_tokens = text_visual_max_tokens
        self.mode = mode

    def _measure(self, name: str, operation, metrics: dict[str, dict]):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)  # perf-lint-ok: cold per-stage benchmark timing
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        result = operation()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)  # perf-lint-ok: cold per-stage benchmark timing
        values = {"seconds": time.perf_counter() - started}
        if self.device.type == "cuda":
            values.update(
                allocated_gib=torch.cuda.memory_allocated(self.device) / 2**30,
                reserved_gib=torch.cuda.memory_reserved(self.device) / 2**30,
                peak_allocated_gib=torch.cuda.max_memory_allocated(self.device) / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved(self.device) / 2**30,
            )
        metrics[name] = values
        logger.info("MiniMax H3 inference stage %s: %s", name, values)
        return result

    @staticmethod
    def _conditioning_task(images=(), references=(), keyframe_anchors=()) -> str:
        if references:
            return "ref2va"
        if not images:
            return "t2va"
        if tuple(keyframe_anchors) == ("last",):
            return "l2va"
        if tuple(keyframe_anchors) == ("first",):
            return "i2va"
        return "fl2va"

    def _encode_prompt(self, prompt: str, images=(), references=(), keyframe_anchors=()) -> dict[str, torch.Tensor]:
        task = self._conditioning_task(images, references, keyframe_anchors)
        encoder = create_conditioning_encoder(
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            task=task,
            device=str(self.device),
            dtype="bfloat16",
            quantization=self.text_encoder_quantization,
            blocks_to_stream=self.text_encoder_blocks_to_stream,
            nvfp4_scaled_mm=self.text_encoder_nvfp4_scaled_mm,
            reference_image_short_edge=self.reference_image_short_edge,
            reference_image_size_mode=self.reference_image_size_mode,
            reference_image_max_pixels=self.reference_image_max_pixels,
            reference_video_short_edge=self.reference_video_short_edge,
            reference_video_max_pixels=self.reference_video_max_pixels,
            text_visual_max_pixels=self.text_visual_max_pixels,
            text_visual_max_tokens=self.text_visual_max_tokens,
        )
        try:
            conditioning = (
                encoder.encode_reference_prompt(prompt, references) if references else encoder.encode_prompt(prompt, images)
            )
            null_conditioning = None
            if self.null_guidance_scale > 0:
                # Encode both presentations in the same encoder session.
                null_conditioning = encoder.encode_null_conditioning(prompt, images, references)
        finally:
            encoder.close()
            del encoder
        gc.collect()
        clean_memory_on_device(self.device)
        from musubi_tuner.minimax_h3.learned_context import apply_learned_context

        if null_conditioning is not None:
            # The same composition as the prompted presentation, so the two keep
            # one token layout and the guidance combines them row by row.
            self._null_conditioning = apply_learned_context(
                null_conditioning,
                self.learned_context,
                self.learned_context_composition,
            )
        return apply_learned_context(
            conditioning,
            self.learned_context,
            self.learned_context_composition,
        )

    def _prepare_keyframes(
        self,
        request: H3GenerationRequest,
        height: int,
        width: int,
    ) -> tuple[list[Image.Image], tuple[str | int, ...]]:
        images = []
        anchors = []
        if request.one_frame_placed:
            for path in request.condition_images:
                with Image.open(path) as image:
                    images.append(prepare_keyframe_image(ImageOps.exif_transpose(image), height, width, stretch=True))
            for reference in request.references:
                if reference.role in (ReferenceRole.FIRST_FRAME, ReferenceRole.LAST_FRAME, ReferenceRole.KEYFRAME):
                    with Image.open(reference.path) as image:
                        images.append(prepare_keyframe_image(ImageOps.exif_transpose(image), height, width, stretch=True))
            return images, ()
        for reference in request.references:
            if reference.role is ReferenceRole.FIRST_FRAME:
                with Image.open(reference.path) as image:
                    images.append(prepare_keyframe_image(ImageOps.exif_transpose(image), height, width, stretch=True))
                anchors.append("first")
            elif reference.role is ReferenceRole.LAST_FRAME:
                with Image.open(reference.path) as image:
                    images.append(prepare_keyframe_image(ImageOps.exif_transpose(image), height, width, stretch=False))
                anchors.append("last")
            elif reference.role is ReferenceRole.KEYFRAME:
                # An anchor is a clean row carrying a temporal position, and the
                # packing treats an interior index exactly as it treats the ends.
                with Image.open(reference.path) as image:
                    images.append(prepare_keyframe_image(ImageOps.exif_transpose(image), height, width, stretch=False))
                anchors.append(request.resolve_keyframe_index(reference.latent_index))
        return images, tuple(anchors)

    def _prepare_references(self, request: H3GenerationRequest, height: int, width: int):
        modality_by_kind = {
            ReferenceKind.IMAGE: MediaModality.IMAGE,
            ReferenceKind.VIDEO: MediaModality.VIDEO,
            ReferenceKind.AUDIO: MediaModality.AUDIO,
        }
        assets = tuple(
            MediaAsset(reference.path, modality_by_kind[reference.kind], "reference")
            for reference in request.references
            if reference.role is ReferenceRole.REFERENCE
        )
        prepared = prepare_references(
            SimpleNamespace(
                h3_media_assets=assets,
                frame_count=request.temporal_shape.frame_count,
                bucket_size=(width, height),
            ),
            self.reference_image_short_edge,
            self.reference_image_size_mode,
            self.reference_image_max_pixels,
            self.reference_video_short_edge,
            self.reference_video_max_pixels,
            **({"video_sample_fps": request.reference_video_fps} if request.reference_video_fps else {}),
        )
        if request.reference_video_stride_rope:
            for reference in prepared:
                if reference.kind is H3ReferenceKind.VIDEO and not reference.aligned_to_target:
                    reference_video_rope_stride(reference.sample_fps, reference.source_fps)
        return prepared

    def _prepare_guides(self, request: H3GenerationRequest, height: int, width: int):
        """Decode request guides and place visual spans on the target canvas."""
        prepared = []
        frame_count = request.temporal_shape.frame_count
        for guide in request.guides:
            frame_index = guide.frame_index if guide.frame_index >= 0 else frame_count + guide.frame_index
            video_guide = None
            audio_guide = None
            if guide.image is not None:
                with Image.open(guide.image) as image:
                    image = prepare_keyframe_image(ImageOps.exif_transpose(image), height, width, stretch=False)
                    video_guide = H3PreparedReference(H3ReferenceKind.IMAGE, image=image.copy())
            elif guide.video is not None:
                values = prepare_references(
                    SimpleNamespace(
                        h3_media_assets=(MediaAsset(guide.video, MediaModality.VIDEO, "reference"),),
                        frame_count=frame_count,
                        bucket_size=(width, height),
                    ),
                    self.reference_image_short_edge,
                    self.reference_image_size_mode,
                    self.reference_image_max_pixels,
                    self.reference_video_short_edge,
                    self.reference_video_max_pixels,
                )
                source = values[0]
                if source.frames is None or not source.frames.shape[0]:
                    raise ValueError(f"H3 guide video {guide.video} contains no frames")
                remaining = frame_count - frame_index
                frames = source.frames[:remaining]
                if frames.shape[0] < 5:
                    image = prepare_keyframe_image(Image.fromarray(frames[0]), height, width, stretch=False)
                    video_guide = H3PreparedReference(H3ReferenceKind.IMAGE, image=image)
                else:
                    valid = trim_reference_frames(frames.shape[0])
                    frames = np.stack(
                        [
                            np.asarray(prepare_keyframe_image(Image.fromarray(frame), height, width, stretch=False))
                            for frame in frames[:valid]
                        ]
                    )
                    video_guide = H3PreparedReference(H3ReferenceKind.VIDEO, frames=frames)
            if guide.audio is not None:
                values = prepare_references(
                    SimpleNamespace(
                        h3_media_assets=(MediaAsset(guide.audio, MediaModality.AUDIO, "reference"),),
                        frame_count=frame_count,
                        bucket_size=(width, height),
                    ),
                    self.reference_image_short_edge,
                    self.reference_image_size_mode,
                    self.reference_image_max_pixels,
                    self.reference_video_short_edge,
                    self.reference_video_max_pixels,
                )
                audio_guide = values[0]
            prepared.append((frame_index, video_guide, audio_guide))
        return tuple(prepared)

    def _load_transformer(self):
        from safetensors.torch import load_file

        from musubi_tuner.minimax_h3.model_loader import load_transformer
        from musubi_tuner.networks import lora_minimax_h3

        loading_device = torch.device("cpu") if self.blocks_to_swap else self.device
        transformer = load_transformer(
            self.model,
            mode=self.mode,
            loading_device=loading_device,
            fp8_scaled=self.fp8_scaled,
            quantization_device=self.device if self.fp8_scaled else None,
            int8_convrot=self.int8_convrot,
            target_device=self.device,
            blocks_to_swap=self.blocks_to_swap,
            block_swap_h2d_only=self.block_swap_h2d_only,
        )
        transformer.requires_grad_(False).eval()
        if self.fused_qk_norm_rope:
            transformer.enable_fused_qk_norm_rope()
        if self.blocks_to_swap:
            swap_config = BlockSwapConfig(
                device=self.device,
                supports_backward=False,
                use_pinned_memory=self.use_pinned_memory_for_block_swap,
                h2d_only=self.block_swap_h2d_only,
                ring_size=self.block_swap_ring_size,
                granularity=self.block_swap_granularity,
            )
            transformer.enable_block_swap(self.blocks_to_swap, swap_config)

        networks = []
        for index, weights_path in enumerate(self.lora_weights):
            multiplier = self.lora_multipliers[index] if index < len(self.lora_multipliers) else 1.0
            _validate_inference_lora_metadata(
                weights_path,
                self.mode,
                self.reference_image_short_edge,
                self.reference_image_size_mode,
                self.reference_image_max_pixels,
                self.reference_video_short_edge,
                self.reference_video_max_pixels,
                self.text_visual_max_pixels,
                self.text_visual_max_tokens,
            )
            weights = load_file(weights_path)
            if lora_minimax_h3.is_foreign_lora(weights):
                # Community speed adapters ship ComfyUI/PEFT key names.
                weights = lora_minimax_h3.convert_foreign_lora(weights)
            network = lora_minimax_h3.create_arch_network_from_weights(
                multiplier,
                weights,
                unet=transformer,
                for_inference=True,
            )
            network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
            info = network.load_state_dict(weights, strict=True)
            if info.missing_keys or info.unexpected_keys:
                raise RuntimeError(f"strict H3 LoRA load failed: {info}")
            network.to(self.device).eval()
            networks.append(network)
        if self.blocks_to_swap:
            transformer.move_to_device_except_swap_blocks(self.device)
            transformer.switch_block_swap_for_inference()
        else:
            transformer.to(self.device)
        if self.compile_model:
            from musubi_tuner.utils import model_utils

            targets = model_utils.resolve_compile_block_lists(transformer, ("blocks", "token_refiner.blocks"))
            transformer = model_utils.compile_transformer(
                self.compile_options,
                transformer,
                targets,
                disable_linear=self.blocks_to_swap > 0,
            )
        return transformer, networks

    @staticmethod
    def _set_lora_multiplier(networks, multiplier: float | None) -> None:
        """Scale every adapter module, or restore each module's own multiplier."""
        for network in networks:
            for module in getattr(network, "unet_loras", ()):
                if not hasattr(module, "_h3_base_multiplier"):
                    module._h3_base_multiplier = module.multiplier
                module.multiplier = module._h3_base_multiplier if multiplier is None else multiplier

    def _upscale_video_latents(self, latents: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """Resample video latents to the second-pass canvas.

        Spatial only: the frame count and the audio track are the same in both
        passes, and it is the canvas that changes.
        """
        frames = latents.shape[2]
        flat = latents.transpose(1, 2).flatten(0, 1)
        target = (height // VIDEO_SPATIAL_COMPRESSION, width // VIDEO_SPATIAL_COMPRESSION)
        flat = torch.nn.functional.interpolate(flat, size=target, mode="bicubic", align_corners=False)
        return flat.unflatten(0, (latents.shape[0], frames)).transpose(1, 2).contiguous()

    def _denoise_two_pass(self, denoise, networks, height: int, width: int, metrics: dict, first_pass_kwargs: dict) -> tuple:
        """Settle motion on a small canvas, then refine on the full one.

        A speed adapter trades motion for steps, so it is kept out of the pass
        that decides the motion and applied to the pass that only sharpens what
        is already decided.
        """
        # The canvas multiple, not the latent cell: a canvas the model refuses is
        # the one error this path cannot recover from mid-run.
        small_height = _round_to(height * self.first_pass_scale, CANVAS_MULTIPLE)
        small_width = _round_to(width * self.first_pass_scale, CANVAS_MULTIPLE)
        first_steps = self.first_pass_steps or self.num_inference_steps
        if not self.first_pass_lora:
            self._set_lora_multiplier(networks, 0.0)
            # With the adapters off there is no field to restore; a null forward
            # would only switch them back on for the rest of the pass.
            first_pass_kwargs = {**first_pass_kwargs, "null_guidance": None}
        try:
            video, audio = self._measure(
                "first_pass",
                lambda: denoise(
                    height=small_height,
                    width=small_width,
                    num_inference_steps=first_steps,
                    **first_pass_kwargs,
                ),
                metrics,
            )
        finally:
            self._set_lora_multiplier(networks, None)
        video = self._upscale_video_latents(video, height, width)
        return self._measure(
            "second_pass",
            lambda: denoise(
                height=height,
                width=width,
                num_inference_steps=self.num_inference_steps,
                init_video=video,
                init_audio=audio,
                denoise_strength=self.second_pass_strength,
            ),
            metrics,
        )

    def _upscale_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Enlarge the finished video latent with the trained upscaler.

        H3 is trained at one megapixel and adds no detail above it on its own,
        which is why the released pipeline reaches 1440p through a second model
        that was never published. Enlarging in latent space rather than out in
        pixels is what keeps speech and lip movement intact.
        """
        from musubi_tuner.minimax_h3.component_loader import load_video_vae_encoder
        from musubi_tuner.minimax_h3.latent_upscaler import load_latent_upscaler

        # The statistics come from this run's VAE rather than a copy kept beside
        # the upscaler, so a checkpoint with different ones cannot disagree.
        statistics = load_video_vae_encoder(self.video_vae, "cpu")
        upscaler = load_latent_upscaler(
            self.latent_upscaler,
            self.device,
            torch.bfloat16,
            latents_mean=statistics.latents_mean,
            latents_std=statistics.latents_std,
        )
        del statistics
        try:
            # Target slots are independent images, so each slot is enlarged on
            # its own rather than as a frame of one clip.
            slices = latents.split(1, dim=2) if latents.shape[2] > 1 and getattr(self, "_slot_latents", False) else (latents,)
            enlarged = torch.cat(
                [upscaler(value.to(self.device, torch.bfloat16), scale=self.latent_upscale_scale) for value in slices], dim=2
            )
        finally:
            del upscaler
            clean_memory_on_device(self.device)
        return enlarged.float()

    def _save_target_slots(self, request: H3GenerationRequest, video_latents: torch.Tensor) -> None:
        """Decode every target slot on its own and save one image per slot.

        Slots never pass through the video VAE together, so no slot is decoded
        as the temporal neighbour of another. The audio placeholder is not decoded.
        """
        paths = target_slot_output_paths(request.output, request.one_frame_target_indices)
        if video_latents.shape[2] != len(paths):
            raise ValueError(f"MiniMax H3 produced {video_latents.shape[2]} target slots, expected {len(paths)}")
        video_decoder = load_video_vae_decoder(self.video_vae, "cpu")
        video_decoder.to(self.device).eval()
        try:
            for slot, path in enumerate(paths):
                video = video_decoder.decode(video_latents[:, :, slot : slot + 1].to(self.device)).cpu()
                frame = video[0, :, 0].permute(1, 2, 0).clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(frame).save(path)
        finally:
            video_decoder.to("cpu")
            clean_memory_on_device(self.device)

    @torch.no_grad()
    def generate(self, request: H3GenerationRequest) -> None:
        metrics: dict[str, dict] = {}
        self._slot_latents = request.one_frame_target_indices is not None
        for path in self.lora_weights:
            warn_target_slot_metadata(path, request)
        total_started = time.perf_counter()
        height, width = (
            (self.height, self.width) if self.height is not None else resolve_canvas_size(request.ratio, request.canvas_reference())
        )
        shape = request.temporal_shape
        # Keyframes and references are encoded against a canvas, so a first pass
        # on a smaller one needs its own copies: rows encoded for the full canvas
        # do not fit the smaller layout.
        first_pass_size = (
            (_round_to(height * self.first_pass_scale, CANVAS_MULTIPLE), _round_to(width * self.first_pass_scale, CANVAS_MULTIPLE))
            if self.first_pass_scale
            else None
        )
        first_pass_kwargs: dict = {}
        references = None
        prepared_references = ()
        route = request.reference_route
        qwen_images_presented = route_presents_qwen_images(route)
        dit_rows_kept = route_keeps_dit_rows(route)
        if request.mode == "reference":
            prepared_references = self._prepare_references(request, height, width)
            prepared_guides = self._prepare_guides(request, height, width)
            images, anchors = self._prepare_keyframes(request, height, width)
            conditioning = self._measure(
                "text_conditioning",
                lambda: (
                    self._encode_prompt(request.prompt, references=prepared_references)
                    if qwen_images_presented
                    else self._encode_prompt(request.prompt)
                ),
                metrics,
            )
            references = (
                self._measure(
                    "reference_encoding",
                    lambda: encode_reference_media(
                        self.video_vae,
                        self.audio_vae,
                        prepared_references,
                        self.device,
                        **({"video_stride_rope": True} if request.reference_video_stride_rope else {}),
                    ),
                    metrics,
                )
                if prepared_references and dit_rows_kept
                else H3EncodedReferences((), torch.empty(0, 96), torch.empty(0, 32))
            )
            guides = (
                self._measure(
                    "guide_encoding",
                    lambda: encode_guide_media(
                        self.video_vae,
                        self.audio_vae,
                        prepared_guides,
                        shape.audio_latent_frames,
                        self.device,
                    ),
                    metrics,
                )
                if prepared_guides
                else None
            )
            keyframe_rows = (
                self._measure(
                    "keyframe_encoding",
                    lambda: torch.cat(encode_keyframe_images(self.video_vae, images, self.device)),
                    metrics,
                )
                if images
                else None
            )
            if first_pass_size is not None:
                small = self._prepare_references(request, *first_pass_size)
                first_pass_kwargs["references"] = (
                    self._measure(
                        "first_pass_reference_encoding",
                        lambda: encode_reference_media(
                            self.video_vae,
                            self.audio_vae,
                            small,
                            self.device,
                            **({"video_stride_rope": True} if request.reference_video_stride_rope else {}),
                        ),
                        metrics,
                    )
                    if small and dit_rows_kept
                    else H3EncodedReferences((), torch.empty(0, 96), torch.empty(0, 32))
                )
                small_guides = self._prepare_guides(request, *first_pass_size)
                if small_guides:
                    encoded_small_guides = self._measure(
                        "first_pass_guide_encoding",
                        lambda: encode_guide_media(
                            self.video_vae,
                            self.audio_vae,
                            small_guides,
                            shape.audio_latent_frames,
                            self.device,
                        ),
                        metrics,
                    )
                    first_pass_kwargs.update(
                        guide_geometries=encoded_small_guides.geometries,
                        guide_video_rows=encoded_small_guides.video_rows,
                        guide_audio_rows=encoded_small_guides.audio_rows,
                    )
                if images:
                    small_images, small_anchors = self._prepare_keyframes(request, *first_pass_size)
                    first_pass_kwargs["keyframe_rows"] = self._measure(
                        "first_pass_keyframe_encoding",
                        lambda: torch.cat(encode_keyframe_images(self.video_vae, small_images, self.device)),
                        metrics,
                    )
                    first_pass_kwargs["keyframe_anchors"] = small_anchors
                    del small_images
                del small
            reference_kinds = [reference.kind.name.lower() for reference in prepared_references]
            prepared_references = ()
            gc.collect()
        else:
            images, anchors = self._prepare_keyframes(request, height, width)
            conditioning = self._measure(
                "text_conditioning",
                lambda: self._encode_prompt(request.prompt, images if qwen_images_presented else (), keyframe_anchors=anchors),
                metrics,
            )
            if not dit_rows_kept:
                # The timed controls reach the model through Qwen3-VL only.
                images = []
            keyframe_rows = (
                self._measure(
                    "keyframe_encoding",
                    lambda: torch.cat(encode_keyframe_images(self.video_vae, images, self.device)),
                    metrics,
                )
                if images
                else None
            )
            if first_pass_size is not None and images:
                small_images, small_anchors = self._prepare_keyframes(request, *first_pass_size)
                first_pass_kwargs["keyframe_rows"] = self._measure(
                    "first_pass_keyframe_encoding",
                    lambda: torch.cat(encode_keyframe_images(self.video_vae, small_images, self.device)),
                    metrics,
                )
                first_pass_kwargs["keyframe_anchors"] = small_anchors
                del small_images
            reference_kinds = []
        loaded_transformer = self._measure("transformer_load", self._load_transformer, metrics)
        transformer, networks = loaded_transformer
        del loaded_transformer
        generator = torch.Generator(device=self.device).manual_seed(request.seed)
        base_kwargs = dict(
            height=height,
            width=width,
            frame_count=shape.frame_count,
            num_inference_steps=self.num_inference_steps,
            generator=generator,
            device=self.device,
            condition_seed=request.seed,
        )
        if request.one_frame_target_index is not None:
            base_kwargs["one_frame_target_index"] = request.one_frame_target_index
        if request.one_frame_target_indices is not None:
            base_kwargs["one_frame_target_indices"] = request.one_frame_target_indices
            base_kwargs["target_noise_coupling"] = request.target_noise_coupling
        if request.one_frame_placed and references is None and dit_rows_kept:
            base_kwargs["one_frame_control_indices"] = request.one_frame_control_indices
        elif request.one_frame_target_indices is not None and references is None and request.one_frame_control_indices:
            # Controls kept out of the DiT still take part in the slot placement.
            base_kwargs["one_frame_placement_indices"] = request.one_frame_control_indices
        if references is not None and route != "dual":
            base_kwargs["reference_route"] = route
            if not dit_rows_kept:
                # Image references span one rotary unit each; the target keeps
                # the start it has under the dual route.
                base_kwargs["reserved_reference_time"] = float(len(reference_kinds))
        if self.null_guidance_scale > 0:
            if self._null_conditioning is None:
                raise RuntimeError("MiniMax H3 null guidance: the null presentation was not encoded")
            base_kwargs["null_guidance"] = H3NullGuidance(
                scale=self.null_guidance_scale,
                null_text_hidden=self._null_conditioning[H3_TEXT_HIDDEN_KEY],
                null_token_tags=self._null_conditioning.get(H3_TEXT_TOKEN_TAGS_KEY),
                # The adapters are runtime LoRA modules: multiplier 0 is the
                # frozen checkpoint, None restores the configured multipliers.
                set_adapter=lambda on, nets=networks: self._set_lora_multiplier(nets, None if on else 0.0),
            )
        if references is not None:
            if self.ref_compression is not None:
                base_kwargs["ref_compression"] = self.ref_compression
            base_kwargs.update(references=references, keyframe_rows=keyframe_rows, keyframe_anchors=anchors)
            if guides is not None:
                base_kwargs.update(
                    guide_geometries=guides.geometries,
                    guide_video_rows=guides.video_rows,
                    guide_audio_rows=guides.audio_rows,
                )

            # Overrides let a pass reuse this call with another canvas, another
            # step count, its own conditioning, and the latents of the pass before.
            def denoise(**overrides):
                merged = {**base_kwargs, **overrides}
                return denoise_ref2va(transformer, conditioning, merged.pop("references"), **merged)

        else:
            base_kwargs.update(
                keyframe_rows=keyframe_rows,
                keyframe_anchors=anchors,
                sampler=self.sampler,
                base_schedule=self.base_schedule,
                video_shift=self.video_shift,
                audio_shift=self.audio_shift,
                sde_eta=self.sde_eta,
                res_c2=self.res_c2,
            )

            def denoise(**overrides):
                return denoise_fl2va(transformer, conditioning, **{**base_kwargs, **overrides})

        with count_model_evaluations(transformer) as evaluation_counts:
            if self.first_pass_scale:
                video_latents, audio_latents = self._measure(
                    "two_pass_denoising",
                    # Bound by value: the name is deleted further down, and a lambda
                    # holding it by reference would depend on call order to survive.
                    lambda nets=networks: self._denoise_two_pass(denoise, nets, height, width, metrics, first_pass_kwargs),
                    metrics,
                )
            else:
                video_latents, audio_latents = self._measure(
                    "joint_denoising",
                    denoise,
                    metrics,
                )
        video_latents = video_latents.cpu()
        audio_latents = audio_latents.cpu()
        del networks
        transformer = None
        gc.collect()
        clean_memory_on_device(self.device)

        # Release the transformer before allocating upscaler activations.
        if self.latent_upscaler is not None and self.latent_upscale_scale > 1.0:
            video_latents = self._measure("latent_upscale", lambda: self._upscale_latents(video_latents), metrics).cpu()

        metadata = {
            "prompt": request.prompt,
            "seed": request.seed,
            "height": height,
            "width": width,
            "frames": shape.frame_count,
            "sigma_points": self.num_inference_steps,
            "model_evaluations": evaluation_counts["model_evaluations"],
            "sampler": self.sampler,
            "base_schedule": self.base_schedule,
            "video_shift": self.video_shift,
            "audio_shift": self.audio_shift,
            "sde_eta": self.sde_eta,
            "res_c2": self.res_c2,
            "lora_weights": [path.name for path in self.lora_weights],
            "keyframe_anchors": list(anchors),
            "reference_kinds": reference_kinds,
            "one_frame_target_index": request.one_frame_target_index,
            "one_frame_target_indices": request.one_frame_target_indices,
            "one_frame_control_indices": request.one_frame_control_indices,
            "target_noise_coupling": request.target_noise_coupling,
            "reference_route": route,
            "learned_context_composition": getattr(self, "learned_context_composition", "prepend"),
            "first_pass_scale": self.first_pass_scale,
            "first_pass_steps": self.first_pass_steps,
            "second_pass_strength": self.second_pass_strength,
            "null_guidance_scale": self.null_guidance_scale,
            "metrics": metrics,
        }

        def save_image_metadata(paths):
            metrics["total"] = {"seconds": time.perf_counter() - total_started}
            for slot, path in enumerate(paths):
                image_metadata = dict(metadata)
                if request.one_frame_target_indices is not None:
                    image_metadata.update(target_slot=slot, target_index=request.one_frame_target_indices[slot])
                path.with_suffix(path.suffix + ".json").write_text(json.dumps(image_metadata, indent=2), encoding="utf-8")

        if request.one_frame_target_indices is not None:
            self._measure("video_decode", lambda: self._save_target_slots(request, video_latents), metrics)
            save_image_metadata(target_slot_output_paths(request.output, request.one_frame_target_indices))
            return

        if request.output.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            video_decoder = self._measure("decoder_load", lambda: load_video_vae_decoder(self.video_vae, "cpu"), metrics)
            video_decoder.to(self.device).eval()
            video = self._measure("video_decode", lambda: video_decoder.decode(video_latents.to(self.device)).cpu(), metrics)
            video_decoder.to("cpu")
            clean_memory_on_device(self.device)
            frame_index = min(max(int(getattr(request, "selected_frame", 0)), 0), int(video.shape[2]) - 1)
            frame = video[0, :, frame_index].permute(1, 2, 0).clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
            request.output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame).save(request.output)
            save_image_metadata((request.output,))
            return

        video_decoder, audio_decoder = self._measure(
            "decoder_load",
            lambda: (
                load_video_vae_decoder(self.video_vae, "cpu"),
                load_audio_vae_decoder(self.audio_vae, "cpu"),
            ),
            metrics,
        )
        media = self._measure(
            "sequential_av_decode",
            lambda: decode_latents_sequentially(
                video_decoder,
                audio_decoder,
                video_latents,
                audio_latents,
                self.device,
            ),
            metrics,
        )
        metrics["total"] = {"seconds": time.perf_counter() - total_started}
        save_av_mp4(
            media,
            request.output,
            {**metadata, "fps": media.fps, "sample_rate": media.sample_rate},
        )


def _probe_fused_attention_backward(attention_mode: str) -> None:
    """Fail fast when the selected fused attention build cannot run backward.

    A small BLHD backward call checks backend support before model loading.
    """
    from musubi_tuner.modules.attention import AttentionParams
    from musubi_tuner.modules.attention import attention as musubi_attention

    try:
        tensors = [torch.randn(1, 32, 2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
        out = musubi_attention(tensors, attn_params=AttentionParams.create_attention_params(attention_mode, False))
        out.float().sum().backward()
    except Exception as exc:
        raise ValueError(
            f"MiniMax H3 attention mode {attention_mode!r} cannot run backward on this install ({exc}); "
            "pick --sdpa or a backend whose build supports training"
        ) from exc


def create_training_backend(
    *,
    model: Path,
    device: str | None,
    dtype: str,
    mode: H3TrainingMode,
    attention_mode: str,
    split_attention: bool,
    fp8_scaled: bool = False,
    fp8_scaled_mm: bool = False,
    quantization_device: str | None = None,
    int8_convrot: bool = False,
    adaln_rank: int | None = None,
    fp8_quantization_mode: str = "block",
    convrot_int8: bool = False,
    frozen_nvfp4: bool = False,
    frozen_nvfp4_file: str | None = None,
    frozen_nvfp4_compute: str = "bf16",
    frozen_nvfp4_pack_mode: str = "rtn",
    convrot_int8_bwd: str = "bf16",
    convrot_int8_fwd: str = "int8",
    target_device: str | None = None,
    blocks_to_swap: int = 0,
    block_swap_h2d_only: bool = False,
    low_ram_load: bool = True,
    base_lora_weights: list[dict[str, torch.Tensor]] | None = None,
    base_lora_multipliers: list[float] | None = None,
    reference_image_short_edge: int = REFERENCE_IMAGE_SHORT_EDGE,
    reference_image_size_mode: str = REFERENCE_IMAGE_SIZE_MODE,
    reference_image_max_pixels: int = 0,
    reference_video_short_edge: int = REFERENCE_VIDEO_SHORT_EDGE,
    reference_video_max_pixels: int = REFERENCE_VIDEO_MAX_PIXELS,
    reference_video_fps: float = REFERENCE_VIDEO_FPS,
    text_visual_max_pixels: int = 0,
    text_visual_max_tokens: int = 0,
    max_caption_tokens: int = 0,
    reference_video_stride_rope: bool = False,
):
    """Load the selected released transformer and adapt its training forward to Musubi."""
    if dtype != "bfloat16":
        raise ValueError("MiniMax H3 full-checkpoint training requires bfloat16 compute")
    if attention_mode not in {"torch", "flash", "flash3", "flash4"} or split_attention:
        raise ValueError("the native MiniMax H3 backend supports only unsplit SDPA or FlashAttention 2, 3, or 4")
    if attention_mode != "torch" and torch.cuda.is_available():
        _probe_fused_attention_backward(attention_mode)
    from musubi_tuner.minimax_h3.model_loader import load_transformer

    transformer = load_transformer(
        model,
        mode=mode,
        loading_device=device or "cpu",
        fp8_scaled=fp8_scaled,
        fp8_scaled_mm=fp8_scaled_mm,
        quantization_device=quantization_device,
        int8_convrot=int8_convrot,
        adaln_rank=adaln_rank,
        attention_mode=attention_mode,
        fp8_quantization_mode=fp8_quantization_mode,
        convrot_int8=convrot_int8,
        frozen_nvfp4=frozen_nvfp4,
        **({"frozen_nvfp4_file": frozen_nvfp4_file} if frozen_nvfp4_file else {}),
        **({"frozen_nvfp4_compute": frozen_nvfp4_compute} if frozen_nvfp4_compute != "bf16" else {}),
        **({"frozen_nvfp4_pack_mode": frozen_nvfp4_pack_mode} if frozen_nvfp4_pack_mode != "rtn" else {}),
        convrot_int8_bwd=convrot_int8_bwd,
        convrot_int8_fwd=convrot_int8_fwd,
        target_device=target_device,
        blocks_to_swap=blocks_to_swap,
        block_swap_h2d_only=block_swap_h2d_only,
        low_ram_load=low_ram_load,
        base_lora_weights=base_lora_weights,
        base_lora_multipliers=base_lora_multipliers,
    )
    return _NativeTrainingBackend(
        transformer,
        mode,
        reference_image_short_edge,
        reference_image_size_mode,
        reference_image_max_pixels,
        reference_video_short_edge,
        reference_video_max_pixels,
        reference_video_fps,
        text_visual_max_pixels,
        max_caption_tokens,
        reference_video_stride_rope,
        text_visual_max_tokens,
    )


def _observe_leading_video_rows(
    video_rows: torch.Tensor,
    context_rows: torch.Tensor,
    *,
    condition_rows: int,
    base_timestep: torch.Tensor,
    observed_timestep: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Swap the leading *target* video rows for clean context and pin their sigma.

    ``condition_rows`` is the number of packed rows that precede the target
    block -- keyframes under FL2VA, references under Ref2VA -- so the observed
    span is addressed relative to the target, never to the packed sequence.
    """
    observed = int(context_rows.shape[1])
    target_rows = int(video_rows.shape[1]) - condition_rows
    rows = torch.cat(
        (video_rows[:, :condition_rows], context_rows, video_rows[:, condition_rows + observed :]),
        dim=1,
    )
    schedule = base_timestep.reshape(1).to(dtype=torch.float32).expand(target_rows).clone()
    schedule[:observed] = observed_timestep.reshape(1)[0]
    return rows, schedule


def _observe_leading_audio_rows(
    audio_rows: torch.Tensor,
    context_rows: torch.Tensor,
    *,
    condition_rows: int,
    num_audio_latents: int,
    context_latents: int,
    base_timestep: torch.Tensor,
    observed_timestep: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Swap each channel's leading target audio latents for clean context.

    Packed audio is channel-major, so the observed prefix appears once per
    channel and cannot be expressed as one contiguous slice.
    """
    kept = [audio_rows[:, :condition_rows]]
    for channel in range(AUDIO_CHANNELS):
        start = condition_rows + channel * num_audio_latents
        kept.append(context_rows[:, channel * context_latents : (channel + 1) * context_latents])
        kept.append(audio_rows[:, start + context_latents : start + num_audio_latents])
    rows = torch.cat(kept, dim=1)
    schedule = base_timestep.reshape(1).to(dtype=torch.float32).expand(AUDIO_CHANNELS * num_audio_latents).clone()
    for channel in range(AUDIO_CHANNELS):
        start = channel * num_audio_latents
        schedule[start : start + context_latents] = observed_timestep.reshape(1)[0]
    return rows, schedule


def _pin_observed_rows(
    rows: torch.Tensor,
    clean_rows: torch.Tensor,
    observed: torch.Tensor,
    *,
    condition_rows: int,
    base_timestep: torch.Tensor,
    observed_timestep: torch.Tensor,
    modality: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Present an arbitrary subset of the target rows as clean, pinned context.

    The mask is drawn at target-latent granularity, so it indexes the target
    block alone. Conditioning rows -- keyframes or references -- keep their own
    timestep and are never scored, which is why the mask must be offset past
    them rather than compared against the whole packed sequence.
    """
    target = rows[:, condition_rows:]
    observed = observed.to(rows.device)
    if observed.shape != (target.shape[1],):
        raise ValueError(f"H3 observed {modality} mask has {tuple(observed.shape)} rows for {target.shape[1]} target rows")
    target = torch.where(observed[None, :, None], clean_rows, target)
    rows = torch.cat((rows[:, :condition_rows], target), dim=1)
    schedule = base_timestep.reshape(1).to(dtype=torch.float32).expand(target.shape[1]).clone()
    schedule[observed] = observed_timestep.reshape(1)[0]
    return rows, schedule


@dataclass
class _PreparedTrainingForward:
    """A packed training sequence, built but not yet run.

    Splitting the build from the run is what lets several forwards share one pass
    over the transformer blocks: the layout, the conditioning rows and the row
    schedules are all per-arm and are settled here, while ``decode`` carries the
    per-arm slicing the output needs afterwards.
    """

    kwargs: dict[str, Any]
    decode: Callable[[Any], H3ModelPrediction]
    # Identify shared text sources before device transfer.
    text_source: torch.Tensor | None = None


def _layout_metadata(value):
    """Retain only static metadata. Unversioned inference tensors force a miss."""
    if isinstance(value, torch.Tensor):
        if value.is_inference():
            return object()
        return value, value._version, value.shape, value.dtype, value.device
    if isinstance(value, (tuple, list)):
        return tuple(_layout_metadata(item) for item in value)
    return value


def _target_signature(value):
    return None if value is None else (value.shape, value.dtype, value.device)


class _NativeTrainingBackend:
    supports_paired_conditioning = True
    # --h3_reference_route; the trainer overrides it on the instance. ``dual`` is
    # the released presentation and leaves every packed row unchanged.
    reference_route = "dual"
    ref_compression: RefVisualCompression | None = None

    def __init__(
        self,
        transformer: torch.nn.Module,
        mode: H3TrainingMode = "fl2va",
        reference_image_short_edge: int = REFERENCE_IMAGE_SHORT_EDGE,
        reference_image_size_mode: str = REFERENCE_IMAGE_SIZE_MODE,
        reference_image_max_pixels: int = 0,
        reference_video_short_edge: int = REFERENCE_VIDEO_SHORT_EDGE,
        reference_video_max_pixels: int = REFERENCE_VIDEO_MAX_PIXELS,
        reference_video_fps: float = REFERENCE_VIDEO_FPS,
        text_visual_max_pixels: int = 0,
        max_caption_tokens: int = 0,
        reference_video_stride_rope: bool = False,
        text_visual_max_tokens: int = 0,
    ):
        self.transformer = transformer
        self.mode = mode
        self.reference_image_short_edge = reference_image_short_edge
        self.max_caption_tokens = max_caption_tokens
        self.reference_image_size_mode = reference_image_size_mode
        self.reference_image_max_pixels = reference_image_max_pixels
        self.reference_video_short_edge = reference_video_short_edge
        self.reference_video_max_pixels = reference_video_max_pixels
        self.reference_video_fps = reference_video_fps
        self.reference_video_stride_rope = reference_video_stride_rope
        if reference_video_stride_rope and not reference_video_fps:
            raise ValueError("H3 reference-video stride RoPE requires a positive --reference_video_fps")
        self.text_visual_max_pixels = text_visual_max_pixels
        self.text_visual_max_tokens = text_visual_max_tokens
        # One warning per run: keyframe anchors and cached keyframe visuals are
        # independent, so a divergence is reported once and never repeated.
        self._keyframe_visual_mismatch_warned = False
        self._packing_batch_id = None
        self._packing_entries = {}

    def get_training_transformer(self) -> torch.nn.Module:
        return self.transformer

    def predict_training(self, transformer: torch.nn.Module, *args, **kwargs) -> H3ModelPrediction:
        """One training forward: build the packed sequence, run it, decode it."""
        prepared = self._prepare_training_forward(transformer, *args, **kwargs)
        return prepared.decode(transformer(**prepared.kwargs))

    def predict_training_fused(self, transformer: torch.nn.Module, arms: Sequence[H3FusedArm]) -> list[H3ModelPrediction]:
        """Several training forwards sharing ONE pass over the transformer blocks.

        The arms are built independently -- a privileged teacher presentation
        packs a different, longer sequence than the student's, which is exactly
        why the two cannot be stacked on the batch axis -- and only the block loop
        is shared. Each arm carries its own contexts, so a frozen arm stays under
        ``torch.no_grad()`` with its adapter off while the trainable arm builds
        its graph.

        Under ``--blocks_to_swap`` this is the whole point: the swapped blocks are
        streamed from CPU once per fused call instead of once per arm.
        """
        fused = getattr(transformer, "forward_fused", None)
        if not callable(fused):
            raise TypeError("H3 fused training forwards require a transformer exposing forward_fused()")
        prepared = []
        for arm in arms:
            with (arm.build or nullcontext)():
                prepared.append(self._prepare_training_forward(transformer, **arm.call))
        # Reuse one device copy for arms with the same text source.
        seen_text: dict[tuple, torch.Tensor] = {}
        for item in prepared:
            source = item.text_source
            if source is None:
                continue
            key = (source.data_ptr(), tuple(source.shape), tuple(source.stride()), source.dtype, source.device)
            existing = seen_text.get(key)
            if existing is None:
                seen_text[key] = item.kwargs["encoder_hidden_states"]
            else:
                item.kwargs["encoder_hidden_states"] = existing
        outputs = fused([(item.kwargs, arm.run) for item, arm in zip(prepared, arms)])
        predictions = []
        for item, output, arm in zip(prepared, outputs, arms):
            with (arm.run or nullcontext)():
                predictions.append(item.decode(output))
        return predictions

    _BATCHED_STACKED_KEYS = ("video_hidden_states", "audio_hidden_states", "encoder_hidden_states", "token_tags")
    _BATCHED_SHARED_KEYS = ("timestep", "timestep_indices", "position_ids", "video_indices", "audio_indices", "text_indices")

    def predict_training_group(self, transformer, calls, *, pack_tokens: int | None) -> list[H3ModelPrediction]:
        prepared = [self._prepare_training_forward(transformer, **call) for call in calls]
        outputs = transformer.forward_fused([(item.kwargs, None) for item in prepared], pack_tokens=pack_tokens)
        return [item.decode(output) for item, output in zip(prepared, outputs, strict=True)]

    def predict_training_batched(
        self, transformer: torch.nn.Module, calls: Sequence[dict], text_rows_padded_to: int, *, independent_timesteps: bool = False
    ) -> list[H3ModelPrediction]:
        """One transformer pass over several layout-homogeneous training forwards.

        ``calls`` are exactly the keyword dictionaries :meth:`predict_training`
        accepts, one per item. Every item's text block is padded to
        ``text_rows_padded_to`` (the batch maximum), which makes the packed
        indices, the position grid, and the timestep rows identical across
        items; anything that still disagrees raises instead of silently
        stacking incompatible layouts. Each returned prediction carries the
        graph of the one shared forward, sliced per item.
        """
        if not calls:
            return []
        # Salience is item-specific, so even equally sized references can
        # produce different rotary coordinates. A shared grid would be wrong.
        if self.ref_compression is not None and len(calls) > 1:
            return [self.predict_training(transformer, **call, text_rows_padded_to=text_rows_padded_to) for call in calls]
        prepared = [
            self._prepare_training_forward(transformer, **call, text_rows_padded_to=int(text_rows_padded_to)) for call in calls
        ]
        if len(prepared) == 1:
            return [prepared[0].decode(transformer(**prepared[0].kwargs))]
        first = prepared[0].kwargs
        shared_keys = self._BATCHED_SHARED_KEYS
        if independent_timesteps:
            shared_keys = tuple(key for key in shared_keys if key not in ("timestep", "timestep_indices"))
        layout_diffs: list[torch.Tensor] = []
        for item_kwargs in (item.kwargs for item in prepared[1:]):
            if set(item_kwargs) != set(first):
                raise ValueError("H3 batched micro-batch items disagree on the prepared argument set; refusing to stack")
            for key in shared_keys:
                expected, actual = first[key], item_kwargs[key]
                if expected.shape != actual.shape or expected.dtype != actual.dtype or expected.device != actual.device:
                    raise ValueError(f"H3 batched micro-batch items disagree on the shared packed {key}; refusing to stack")
                layout_diffs.append((expected != actual).any())
            for key in self._BATCHED_STACKED_KEYS:
                if first[key] is None or item_kwargs[key] is None:
                    if first[key] is not item_kwargs[key]:
                        raise ValueError(f"H3 batched micro-batch items disagree on {key} presence; refusing to stack")
                elif first[key].shape != item_kwargs[key].shape and key != "encoder_hidden_states":
                    raise ValueError(f"H3 batched micro-batch items disagree on {key} shape; refusing to stack")
        if layout_diffs and bool(torch.stack(layout_diffs).any()):
            # One device read for every shared-key comparison; the named key is
            # recovered on the failure path only.
            for item_kwargs in (item.kwargs for item in prepared[1:]):
                for key in shared_keys:
                    if not torch.equal(first[key], item_kwargs[key]):
                        raise ValueError(f"H3 batched micro-batch items disagree on the shared packed {key}; refusing to stack")
        merged = dict(first)
        for key in self._BATCHED_STACKED_KEYS:
            parts = [item.kwargs[key] for item in prepared]
            if any(part is None for part in parts):
                merged[key] = None
                continue
            if key == "token_tags":
                merged[key] = torch.stack(parts)
            else:
                merged[key] = torch.cat(parts)
        if independent_timesteps:
            tables, indices = [], []
            offset = 0
            for item in prepared:
                table = item.kwargs["timestep"]
                tables.append(table)
                indices.append(item.kwargs["timestep_indices"] + offset)
                offset += table.shape[0]
            merged["timestep"] = torch.cat(tables)
            merged["timestep_indices"] = torch.stack(indices)
        merged["token_tags_have_padding"] = any(item.kwargs["token_tags_have_padding"] for item in prepared)
        output = transformer(**merged)
        prediction = prepared[0].decode(output)
        predictions = []
        for index in range(len(prepared)):
            # Keep each item's leading batch dimension of 1: consumers downstream
            # (per-item losses, targets) are shaped like a solo prediction.
            video = prediction.video[index : index + 1] if prediction.video is not None else None
            audio = prediction.audio[index : index + 1] if prediction.audio is not None else None
            predictions.append(H3ModelPrediction(video=video, audio=audio))
        return predictions

    _legacy_empty_rank1_warned: bool = False

    @classmethod
    def _sanitize_legacy_empty_conditioning(
        cls,
        batch: dict,
        hidden: torch.Tensor,
        tags: torch.Tensor,
        *,
        prompt_hidden_key: str = H3_TEXT_HIDDEN_KEY,
        prompt_tags_key: str = H3_TEXT_TOKEN_TAGS_KEY,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Collapse legacy [PAD]*N empty caches to v2 single-PAD / visual-only + tag=-1 padding.

        Older caches encoded null instructions as N active PAD tokens:
        - T2VA: N bitwise-identical rank-1 rows (`tags == [1]*N`), which caused
          coherent 37x rank-1 MLP gradient blowups. Keeping row 0 and zeroing
          rows 1..N-1 with tag=-1 matches v2 bit-for-bit.
        - Visual-conditioned tasks (FL2VA/I2VA/L2VA/Ref2VA): visual prefix
          identical to the prompted presentation followed by an active PAD
          instruction tail. Zeroing the diverging trailing TEXT rows with
          tag=-1 recovers the visual-only v2 layout without re-running Qwen.
        """
        version = batch.get(H3_EMPTY_CONDITIONING_VERSION_KEY)
        if version is not None:
            scalar = version[0] if isinstance(version, (list, tuple)) else version
            if isinstance(scalar, torch.Tensor) and scalar.numel() == 1 and int(scalar.item()) >= H3_EMPTY_CONDITIONING_VERSION:
                return hidden, tags
        if hidden.ndim != 2 or hidden.shape[1] != TEXT_DIM or tags.ndim != 1 or tags.shape[0] != hidden.shape[0]:
            return hidden, tags
        text_tag = int(MiniMaxH3TokenTag.TEXT)
        if (
            hidden.shape[0] > 1
            and bool((tags == text_tag).all())
            and bool(hidden[0].any())
            and bool(torch.equal(hidden[1:], hidden[:1].expand_as(hidden[1:])))
        ):
            if not cls._legacy_empty_rank1_warned:
                cls._legacy_empty_rank1_warned = True
                logger.warning(
                    "Detected legacy rank-1 [PAD]*N H3 empty-prompt cache; normalizing to 1 live PAD token + masked "
                    "padding rows (tag=-1). Re-cache with --cache_guidance_empty to persist v2 caches."
                )
            sanitized_hidden = torch.zeros_like(hidden)
            sanitized_hidden[0] = hidden[0]
            sanitized_tags = torch.full_like(tags, -1)
            sanitized_tags[0] = text_tag
            return sanitized_hidden, sanitized_tags
        if bool((tags >= 0).all()) and bool((tags != text_tag).any()) and prompt_hidden_key in batch and prompt_tags_key in batch:
            raw_prompt_h = batch[prompt_hidden_key]
            raw_prompt_t = batch[prompt_tags_key]
            prompt_h = raw_prompt_h[0] if isinstance(raw_prompt_h, (list, tuple)) and len(raw_prompt_h) == 1 else raw_prompt_h
            prompt_t = raw_prompt_t[0] if isinstance(raw_prompt_t, (list, tuple)) and len(raw_prompt_t) == 1 else raw_prompt_t
            if (
                isinstance(prompt_h, torch.Tensor)
                and isinstance(prompt_t, torch.Tensor)
                and prompt_h.shape == hidden.shape
                and prompt_h.dtype == hidden.dtype
                and prompt_h.device == hidden.device
                and prompt_t.shape == tags.shape
                and prompt_t.device == tags.device
                and bool(torch.equal(prompt_t, tags))
            ):
                last_non_text = int((tags != text_tag).nonzero(as_tuple=False)[-1].item())
                if bool(torch.equal(hidden[: last_non_text + 1], prompt_h[: last_non_text + 1])):
                    tail_start = last_non_text + 1
                    while tail_start < hidden.shape[0] and bool(torch.equal(hidden[tail_start], prompt_h[tail_start])):
                        tail_start += 1
                    if tail_start < hidden.shape[0] and bool((tags[tail_start:] == text_tag).all()):
                        if not cls._legacy_empty_rank1_warned:
                            cls._legacy_empty_rank1_warned = True
                            logger.warning(
                                "Detected legacy visual-prefix + [PAD]*N H3 empty-prompt cache; masking trailing "
                                "PAD instruction rows (tag=-1). Re-cache with --cache_guidance_empty to persist v2 caches."
                            )
                        sanitized_hidden = hidden.clone()
                        sanitized_hidden[tail_start:] = 0
                        sanitized_tags = tags.clone()
                        sanitized_tags[tail_start:] = -1
                        return sanitized_hidden, sanitized_tags
        return hidden, tags

    def _validate_presentation(
        self,
        batch,
        config,
        text_hidden,
        text_tags,
        hidden_key,
        tags_key,
        condition_video_anchors,
        *,
        allow_padding_tags: bool = False,
    ):
        conditioning_task = self._one_conditioning_item(batch, H3_CONDITIONING_TASK_KEY, expected_ndim=0)
        cached_caption_cap = batch.get(H3_MAX_CAPTION_TOKENS_KEY)
        if cached_caption_cap is None:
            if self.max_caption_tokens:
                raise ValueError("legacy H3 text cache lacks caption-token cap identity; re-cache conditioning")
        else:
            cached_caption_cap = self._one_conditioning_item(batch, H3_MAX_CAPTION_TOKENS_KEY, expected_ndim=0)
            if cached_caption_cap.dtype != torch.long or int(cached_caption_cap) != self.max_caption_tokens:
                raise ValueError("H3 text cache uses a different h3_max_caption_tokens value; re-cache conditioning")
        cached_text_visual_max_pixels = batch.get(H3_TEXT_VISUAL_MAX_PIXELS_KEY)
        if cached_text_visual_max_pixels is None:
            if self.text_visual_max_pixels:
                raise ValueError("legacy H3 text cache lacks Qwen visual-pixel identity; re-cache conditioning")
        else:
            cached_text_visual_max_pixels = self._one_conditioning_item(batch, H3_TEXT_VISUAL_MAX_PIXELS_KEY, expected_ndim=0)
            if (
                cached_text_visual_max_pixels.dtype != torch.long
                or int(cached_text_visual_max_pixels) != self.text_visual_max_pixels
            ):
                raise ValueError("H3 text cache uses a different h3_text_visual_max_pixels value; re-cache conditioning")
        cached_text_visual_max_tokens = batch.get(H3_TEXT_VISUAL_MAX_TOKENS_KEY)
        if cached_text_visual_max_tokens is None:
            if self.text_visual_max_tokens:
                raise ValueError("legacy H3 text cache lacks Qwen visual-token identity; re-cache conditioning")
        else:
            cached_text_visual_max_tokens = self._one_conditioning_item(batch, H3_TEXT_VISUAL_MAX_TOKENS_KEY, expected_ndim=0)
            if (
                cached_text_visual_max_tokens.dtype != torch.long
                or int(cached_text_visual_max_tokens) != self.text_visual_max_tokens
            ):
                raise ValueError("H3 text cache uses a different h3_text_visual_max_tokens value; re-cache conditioning")
        # The Qwen3-VL half of the route is baked into the text cache, so the
        # cache records it and training must request the same route.
        reference_route = self.reference_route
        validate_reference_route(reference_route)
        cached_route = "dual"
        if H3_REFERENCE_ROUTE_KEY in batch:
            cached_route_id = int(self._one_conditioning_item(batch, H3_REFERENCE_ROUTE_KEY, expected_ndim=0))
            cached_route = next((name for name, value in H3_REFERENCE_ROUTE_IDS.items() if value == cached_route_id), None)
        if cached_route != reference_route:
            raise ValueError(
                f"H3 text cache was written with --h3_reference_route {cached_route}, but training requested "
                f"{reference_route}; re-cache text conditioning with the requested route"
            )
        qwen_images_presented = route_presents_qwen_images(reference_route)
        dit_rows_kept = route_keeps_dit_rows(reference_route)
        if self.mode in ("ref2va", "ref2va_omni"):
            cached_reference_size = batch.get(H3_REFERENCE_IMAGE_SHORT_EDGE_KEY)
            if cached_reference_size is None:
                if self.reference_image_short_edge != REFERENCE_IMAGE_SHORT_EDGE:
                    raise ValueError(
                        "Legacy H3 Ref2VA text cache has no reference-image size identity; "
                        "re-cache text conditioning for a non-default reference_image_short_edge"
                    )
            else:
                cached_reference_size = self._one_conditioning_item(batch, H3_REFERENCE_IMAGE_SHORT_EDGE_KEY, expected_ndim=0)
                if cached_reference_size.dtype != torch.long or int(cached_reference_size) != self.reference_image_short_edge:
                    raise ValueError(
                        f"H3 Ref2VA text cache uses reference short edge {int(cached_reference_size)}, "
                        f"but training requested {self.reference_image_short_edge}; re-cache text conditioning"
                    )
            cached_size_mode = batch.get(H3_REFERENCE_IMAGE_SIZE_MODE_KEY)
            cached_max_pixels = batch.get(H3_REFERENCE_IMAGE_MAX_PIXELS_KEY)
            expected_size_mode = 0 if self.reference_image_size_mode == "short_edge" else 1
            if cached_size_mode is None or cached_max_pixels is None:
                if self.reference_image_size_mode != REFERENCE_IMAGE_SIZE_MODE or self.reference_image_max_pixels:
                    raise ValueError("legacy H3 Ref2VA text cache lacks reference sizing identity; re-cache conditioning")
            else:
                cached_size_mode = self._one_conditioning_item(batch, H3_REFERENCE_IMAGE_SIZE_MODE_KEY, expected_ndim=0)
                cached_max_pixels = self._one_conditioning_item(batch, H3_REFERENCE_IMAGE_MAX_PIXELS_KEY, expected_ndim=0)
                if int(cached_size_mode) != expected_size_mode or int(cached_max_pixels) != self.reference_image_max_pixels:
                    raise ValueError("H3 Ref2VA text cache uses a different reference sizing strategy; re-cache conditioning")
            cached_video_short_edge = batch.get(H3_REFERENCE_VIDEO_SHORT_EDGE_KEY)
            cached_video_max_pixels = batch.get(H3_REFERENCE_VIDEO_MAX_PIXELS_KEY)
            if cached_video_short_edge is None or cached_video_max_pixels is None:
                if (
                    self.reference_video_short_edge != REFERENCE_VIDEO_SHORT_EDGE
                    or self.reference_video_max_pixels != REFERENCE_VIDEO_MAX_PIXELS
                ):
                    raise ValueError("legacy H3 Ref2VA text cache lacks reference-video sizing identity; re-cache conditioning")
            else:
                cached_video_short_edge = self._one_conditioning_item(batch, H3_REFERENCE_VIDEO_SHORT_EDGE_KEY, expected_ndim=0)
                cached_video_max_pixels = self._one_conditioning_item(batch, H3_REFERENCE_VIDEO_MAX_PIXELS_KEY, expected_ndim=0)
                if (
                    int(cached_video_short_edge) != self.reference_video_short_edge
                    or int(cached_video_max_pixels) != self.reference_video_max_pixels
                ):
                    raise ValueError("H3 Ref2VA text cache uses different reference-video sizing; re-cache conditioning")
            cached_video_fps = batch.get(H3_REFERENCE_VIDEO_FPS_KEY)
            if cached_video_fps is None:
                if self.reference_video_fps != REFERENCE_VIDEO_FPS:
                    raise ValueError("legacy H3 Ref2VA text cache lacks reference-video fps identity; re-cache conditioning")
            else:
                cached_video_fps = self._one_conditioning_item(batch, H3_REFERENCE_VIDEO_FPS_KEY, expected_ndim=0)
                if float(cached_video_fps) != float(self.reference_video_fps):
                    raise ValueError(
                        f"H3 Ref2VA text cache uses reference_video_fps={float(cached_video_fps)}, "
                        f"but training requested {float(self.reference_video_fps)}; re-cache conditioning"
                    )
        if text_hidden.ndim != 3 or text_hidden.shape[-1] != config.text_dim:
            raise ValueError(f"H3 {hidden_key} must have shape [batch, tokens, {config.text_dim}]")
        if text_tags.dtype != torch.long or text_tags.shape != (text_hidden.shape[1],):
            raise ValueError(f"H3 {tags_key} must be int64 with one tag per text token")
        min_tag = -1 if allow_padding_tags else int(MiniMaxH3TokenTag.VIDEO)
        if bool(((text_tags < min_tag) | (text_tags > int(MiniMaxH3TokenTag.TEXT))).any()) or not bool((text_tags >= 0).any()):
            raise ValueError("MiniMax H3 text cache contains invalid Ref2VA modality tags")
        if conditioning_task.dtype != torch.long:
            raise ValueError(f"H3 {H3_CONDITIONING_TASK_KEY} must be int64")
        task_id = int(conditioning_task.detach().cpu())
        task_by_id = {value: key for key, value in H3_CONDITIONING_TASK_IDS.items()}
        task = task_by_id.get(task_id)
        if self.mode == "ref2va":
            accepted_tasks = {"ref2va"}
        elif self.mode == "ref2va_omni":
            accepted_tasks = {"ref2va_omni"}
        else:
            accepted_tasks = {"t2va", "i2va", "fl2va", "l2va"}
        if task not in accepted_tasks:
            expected = ", ".join(f"--task {name}" for name in sorted(accepted_tasks))
            raise ValueError(f"MiniMax H3 {self.mode} training requires {expected} conditioning; re-cache text outputs")
        if condition_video_anchors and task not in ("t2va", "ref2va", "ref2va_omni"):
            raise ValueError("H3 custom keyframe anchors require T2VA or Ref2VA conditioning caches")
        has_vision = bool((text_tags == int(MiniMaxH3TokenTag.VIDEO)).any())
        # EXPERIMENTAL Qwen control visuals produce ordinary VIDEO-tagged text
        # rows, indistinguishable from keyframe or reference spans by tag alone.
        # The cache therefore carries an explicit marker, and it is the only thing
        # that tells a T2VA presentation with control spans apart from a stale
        # keyframe cache. No DiT rows are involved either way.
        # EXPERIMENTAL keyframe visuals are the second marked population: target
        # frames shown to Qwen so custom anchors are visible to the conditioner.
        # They too produce VIDEO-tagged text rows and no DiT rows, so the T2VA
        # acceptance check ORs the two markers.
        cached_keyframe_visuals = ()
        if H3_KEYFRAME_VISUALS_KEY in batch:
            cached_keyframe_visuals = tuple(
                int(value) for value in self._one_conditioning_item(batch, H3_KEYFRAME_VISUALS_KEY, expected_ndim=1)
            )
        aligned_guide_count = 0
        if H3_ALIGNED_GUIDE_COUNT_KEY in batch:
            aligned_guide_count = int(self._one_conditioning_item(batch, H3_ALIGNED_GUIDE_COUNT_KEY, expected_ndim=0))
        text_only_ref2va = task == "ref2va" and not has_vision and not aligned_guide_count and qwen_images_presented
        if text_only_ref2va and self._cached_reference_kinds(batch) is None:
            raise ValueError("MiniMax H3 Ref2VA training requires a reference presentation; re-cache with --task ref2va")

        return (
            task,
            qwen_images_presented,
            dit_rows_kept,
            has_vision,
            cached_keyframe_visuals,
            aligned_guide_count,
            text_only_ref2va,
        )

    def _prepare_training_forward(
        self,
        transformer: torch.nn.Module,
        batch: dict,
        video_hidden_states: torch.Tensor | None,
        audio_hidden_states: torch.Tensor | None,
        video_timestep: torch.Tensor,
        audio_timestep: torch.Tensor,
        *,
        conditioning: Literal["prompt", "empty"] | tuple[Literal["prompt", "empty"], ...] = "prompt",
        reference_modality: Literal["av", "video", "audio"] = "av",
        qwen_control_dropout: bool = False,
        extension_video_frames: int = 0,
        extension_audio_latents: int = 0,
        condition_video_anchors: tuple[str | int, ...] = (),
        guide_geometries: tuple[MiniMaxH3GuideGeometry, ...] = (),
        guide_video_latents: tuple[torch.Tensor, ...] = (),
        guide_audio_latents: tuple[torch.Tensor, ...] = (),
        extension_video_context: torch.Tensor | None = None,
        extension_audio_context: torch.Tensor | None = None,
        extension_route: Literal["condition_rows", "per_row_sigma"] = "condition_rows",
        video_row_schedule: torch.Tensor | None = None,
        spatial_density_scale: float = 1.0,
        observed_video_rows: torch.Tensor | None = None,
        observed_audio_rows: torch.Tensor | None = None,
        clean_video_latents: torch.Tensor | None = None,
        clean_audio_latents: torch.Tensor | None = None,
        text_rows_padded_to: int | None = None,
    ) -> _PreparedTrainingForward:
        present = video_hidden_states if video_hidden_states is not None else audio_hidden_states
        if present is None:
            raise ValueError("MiniMax H3 training requires at least one target modality")
        if present.shape[0] != 1 or (
            video_hidden_states is not None and audio_hidden_states is not None and audio_hidden_states.shape[0] != 1
        ):
            raise ValueError("MiniMax H3 training requires batch size 1")
        config = getattr(transformer, "config", getattr(self.transformer, "config", None))
        if config is None:
            raise TypeError("MiniMax H3 transformer must expose its released config")
        if video_hidden_states is not None and (
            video_hidden_states.ndim != 5 or video_hidden_states.shape[1] != config.in_channels
        ):
            raise ValueError(
                f"H3 video input must have shape [1, {config.in_channels}, T, H, W], got {tuple(video_hidden_states.shape)}"
            )
        if audio_hidden_states is not None and (
            audio_hidden_states.ndim != 4 or audio_hidden_states.shape[1:3] != (2, config.audio_in_channels)
        ):
            raise ValueError(
                f"H3 audio input must have shape [1, 2, {config.audio_in_channels}, T], got {tuple(audio_hidden_states.shape)}"
            )

        conditionings = (conditioning,) if isinstance(conditioning, str) else tuple(conditioning)
        if not conditionings or any(value not in ("prompt", "empty", "dop") for value in conditionings):
            raise ValueError("H3 conditioning must contain only 'prompt', 'empty', or 'dop'")
        if len(conditionings) > 2:
            raise ValueError("H3 paired conditioning supports at most two presentations")

        has_qwen_controls = (
            H3_QWEN_CONTROL_VISUALS_KEY in batch
            and int(self._one_conditioning_item(batch, H3_QWEN_CONTROL_VISUALS_KEY, expected_ndim=0)) > 0
        )
        text_presentations: list[tuple[torch.Tensor, torch.Tensor, str, str]] = []
        for presentation in conditionings:
            if presentation == "prompt":
                hidden_key, tags_key = H3_TEXT_HIDDEN_KEY, H3_TEXT_TOKEN_TAGS_KEY
            elif presentation == "empty":
                hidden_key, tags_key = H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY
            else:
                hidden_key, tags_key = H3_DOP_TEXT_HIDDEN_KEY, H3_DOP_TEXT_TOKEN_TAGS_KEY
            if reference_modality != "av":
                if self.mode not in ("ref2va", "ref2va_omni"):
                    raise ValueError("reference modality selection is only valid for Ref2VA training")
                hidden_key = reference_variant_key(hidden_key, reference_modality)
                tags_key = reference_variant_key(tags_key, reference_modality)
            if qwen_control_dropout and has_qwen_controls and presentation != "dop":
                # The control-free twin of whichever presentation the branches above
                # selected: dropout composes with the empty branch and with every
                # reference-modality variant rather than replacing them.
                hidden_key = qwen_control_dropout_key(hidden_key)
                tags_key = qwen_control_dropout_key(tags_key)
                missing = [key for key in (hidden_key, tags_key) if key not in batch]
                if missing:
                    raise KeyError(
                        "--h3_qwen_control_dropout_rate requires a text cache written with --h3_qwen_control_dropout; missing "
                        + ", ".join(missing)
                    )
            pres_hidden = self._one_conditioning_item(batch, hidden_key, expected_ndim=2)
            pres_tags = self._one_conditioning_item(batch, tags_key, expected_ndim=1)
            if presentation == "empty":
                prompt_h_key, prompt_t_key = H3_TEXT_HIDDEN_KEY, H3_TEXT_TOKEN_TAGS_KEY
                if reference_modality != "av":
                    prompt_h_key = reference_variant_key(prompt_h_key, reference_modality)
                    prompt_t_key = reference_variant_key(prompt_t_key, reference_modality)
                if qwen_control_dropout and has_qwen_controls:
                    prompt_h_key = qwen_control_dropout_key(prompt_h_key)
                    prompt_t_key = qwen_control_dropout_key(prompt_t_key)
                pres_hidden, pres_tags = self._sanitize_legacy_empty_conditioning(
                    batch,
                    pres_hidden,
                    pres_tags,
                    prompt_hidden_key=prompt_h_key,
                    prompt_tags_key=prompt_t_key,
                )
            text_presentations.append((pres_hidden, pres_tags, hidden_key, tags_key, presentation))

        text_hidden, text_tags, hidden_key, tags_key, _ = text_presentations[0]
        per_presentation_tags: list[torch.Tensor] | None = None
        if len(text_presentations) > 1:
            merged_tags = text_tags.clone()
            tags_differ = False
            for paired_hidden, paired_tags, paired_hidden_key, paired_tags_key, paired_kind in text_presentations[1:]:
                if paired_hidden.shape != text_hidden.shape:
                    raise H3PairedConditioningUnsupportedError(
                        "H3 prompt and empty conditioning do not share one packed text layout; using sequential teachers"
                    )
                if paired_hidden.dtype != text_hidden.dtype:
                    raise H3PairedConditioningUnsupportedError(
                        f"H3 {hidden_key} and {paired_hidden_key} use different dtypes; using sequential teachers"
                    )
                if paired_tags.dtype != text_tags.dtype:
                    raise H3PairedConditioningUnsupportedError(
                        f"H3 {tags_key} and {paired_tags_key} use different dtypes; using sequential teachers"
                    )
                if paired_tags.shape != text_tags.shape:
                    raise H3PairedConditioningUnsupportedError(
                        "H3 prompt and empty conditioning do not share one packed text layout; using sequential teachers"
                    )
                if not torch.equal(paired_tags, text_tags):
                    min_tag_first = -1 if text_presentations[0][4] == "empty" else int(MiniMaxH3TokenTag.VIDEO)
                    min_tag_other = -1 if paired_kind == "empty" else int(MiniMaxH3TokenTag.VIDEO)
                    if (
                        bool(((text_tags < min_tag_first) | (text_tags > int(MiniMaxH3TokenTag.TEXT))).any())
                        or bool(((paired_tags < min_tag_other) | (paired_tags > int(MiniMaxH3TokenTag.TEXT))).any())
                        or not bool((paired_tags >= 0).any())
                        or not bool((text_tags >= 0).any())
                    ):
                        raise H3PairedConditioningUnsupportedError(
                            "H3 prompt and empty conditioning do not share one packed text layout; using sequential teachers"
                        )
                    both_valid = (paired_tags >= 0) & (text_tags >= 0)
                    if not bool(torch.equal(paired_tags[both_valid], text_tags[both_valid])):
                        raise H3PairedConditioningUnsupportedError(
                            "H3 prompt and empty conditioning do not share one packed text layout; using sequential teachers"
                        )
                    merged_tags = torch.maximum(merged_tags, paired_tags)
                    tags_differ = True
            text_hidden = torch.stack([value[0] for value in text_presentations])
            if tags_differ:
                text_tags = merged_tags
                per_presentation_tags = [value[1] for value in text_presentations]
        else:
            text_hidden = text_hidden[None]
        # At most eight presentations of the current batch. Metadata tensors
        # key by identity and mutation version, never by a device-side comparison.
        # Payloads (including reference rows) are read afresh below.
        if self._packing_batch_id != id(batch):
            self._packing_entries.clear()
            self._packing_batch_id = id(batch)
        metadata_keys = (
            tags_key,
            H3_CONDITIONING_TASK_KEY,
            H3_MAX_CAPTION_TOKENS_KEY,
            H3_TEXT_VISUAL_MAX_PIXELS_KEY,
            H3_TEXT_VISUAL_MAX_TOKENS_KEY,
            H3_REFERENCE_ROUTE_KEY,
            H3_REFERENCE_IMAGE_SHORT_EDGE_KEY,
            H3_REFERENCE_IMAGE_SIZE_MODE_KEY,
            H3_REFERENCE_IMAGE_MAX_PIXELS_KEY,
            H3_REFERENCE_VIDEO_SHORT_EDGE_KEY,
            H3_REFERENCE_VIDEO_MAX_PIXELS_KEY,
            H3_REFERENCE_VIDEO_FPS_KEY,
            H3_KEYFRAME_VISUALS_KEY,
            H3_ALIGNED_GUIDE_COUNT_KEY,
            H3_VIDEO_GEOMETRY_KEY,
            H3_ONE_FRAME_TARGET_INDEX_KEY,
            H3_ONE_FRAME_TARGET_INDICES_KEY,
            H3_ONE_FRAME_CONTROL_INDICES_KEY,
            "video_loss_mask",
            "audio_loss_mask",
        )
        reference_metadata = (
            H3_REFERENCE_KINDS_KEY,
            H3_REFERENCE_VIDEO_SHAPES_KEY,
            H3_REFERENCE_AUDIO_LENGTHS_KEY,
            H3_REFERENCE_ALIGNED_KEY,
            H3_REFERENCE_VIDEO_SOURCE_FPS_KEY,
        )
        key = (
            self.mode,
            self.reference_route,
            self.max_caption_tokens,
            self.text_visual_max_pixels,
            self.text_visual_max_tokens,
            self.reference_image_short_edge,
            self.reference_image_size_mode,
            self.reference_image_max_pixels,
            self.reference_video_short_edge,
            self.reference_video_max_pixels,
            self.reference_video_fps,
            self.reference_video_stride_rope,
            tuple(getattr(config, "patch_size", ())),
            config.text_dim,
            torch.is_inference_mode_enabled(),
            conditionings,
            tuple(_layout_metadata(value[1]) for value in text_presentations),
            reference_modality,
            qwen_control_dropout,
            has_qwen_controls,
            _target_signature(text_hidden),
            text_rows_padded_to,
            _target_signature(video_hidden_states),
            _target_signature(audio_hidden_states),
            extension_route,
            extension_video_frames,
            extension_audio_latents,
            tuple((type(anchor), anchor) for anchor in condition_video_anchors),
            tuple(guide_geometries),
            spatial_density_scale,
            _target_signature(extension_video_context),
            _target_signature(extension_audio_context),
            _layout_metadata(observed_video_rows),
            _layout_metadata(observed_audio_rows),
            tuple((name, _layout_metadata(batch[name])) for name in metadata_keys if name in batch),
            tuple((name, _layout_metadata(value)) for name, value in batch.items() if name.startswith(reference_metadata)),
        )
        # Teacher references derive geometry directly from dynamic target tensors.
        if H3_TEACHER_REFERENCE_VIDEO_KEY in batch:
            static = {}
        else:
            if len(self._packing_entries) >= 8 and key not in self._packing_entries:
                self._packing_entries.pop(next(iter(self._packing_entries)))
            static = self._packing_entries.setdefault(key, {})
        if "presentation" not in static:
            static["presentation"] = self._validate_presentation(
                batch,
                config,
                text_hidden,
                text_tags,
                hidden_key,
                tags_key,
                condition_video_anchors,
                allow_padding_tags=("empty" in conditionings),
            )
        (task, qwen_images_presented, dit_rows_kept, has_vision, cached_keyframe_visuals, aligned_guide_count, text_only_ref2va) = (
            static["presentation"]
        )
        reference_sparse_layout = None
        if task in ("ref2va", "ref2va_omni"):
            # Masked and per-row-sigma conditioning only pin rows inside the
            # target block, which the Ref2VA layout carries unchanged behind its
            # reference prefix. Arbitrary keyframe guides have their own
            # reference-aware rows below; generic condition-row extension does not.
            if (extension_video_frames or extension_audio_latents) and extension_route != "per_row_sigma":
                raise ValueError(
                    "H3 Ref2VA extension is only supported on the per_row_sigma route; "
                    "pass --h3_extension_route per_row_sigma, or use FL2VA training with --task t2va caches"
                )
        else:
            t2va_only_conditioning = {
                "observed video rows": observed_video_rows,
                "observed audio rows": observed_audio_rows,
                "clean video latents": clean_video_latents,
                "clean audio latents": clean_audio_latents,
                "video extension context": extension_video_context,
                "audio extension context": extension_audio_context,
            }
            requested_t2va_only = [name for name, value in t2va_only_conditioning.items() if value is not None]
            if task != "t2va" and requested_t2va_only:
                raise ValueError(
                    f"H3 {task.upper()} caches cannot represent {', '.join(requested_t2va_only)}; "
                    "disable that conditioning option, or use FL2VA training with --task t2va caches"
                )
        if task == "t2va" and has_vision and not (has_qwen_controls or cached_keyframe_visuals):
            raise ValueError("MiniMax H3 T2VA training requires text-only conditioning; re-cache with --task t2va")
        if condition_video_anchors and cached_keyframe_visuals and not self._keyframe_visual_mismatch_warned:
            # The pinned rows and the presented frames are independently valid --
            # one lives in latent space, the other in decoded pixel frames -- so a
            # divergence is worth naming once and never worth failing on.
            pinned = tuple(
                0 if anchor == "first" else H3_KEYFRAME_VISUAL_LAST if anchor == "last" else int(anchor)
                for anchor in condition_video_anchors
            )
            if set(pinned) != set(cached_keyframe_visuals):
                self._keyframe_visual_mismatch_warned = True
                logger.warning(
                    "H3 keyframe anchors pin %s while the text cache presents %s to the conditioner; "
                    "re-cache with --h3_keyframe_visuals %s to show the anchored frames",
                    format_keyframe_visuals(pinned),
                    format_keyframe_visuals(cached_keyframe_visuals),
                    format_keyframe_visuals(pinned),
                )
        if task in ("i2va", "fl2va", "l2va") and not has_vision and qwen_images_presented:
            raise ValueError(f"MiniMax H3 {task.upper()} training requires keyframe vision rows; re-cache with --task {task}")
        patch_size = tuple(config.patch_size)
        model_device = present.device
        if video_hidden_states is None:
            geometry = self._one_conditioning_item(batch, H3_VIDEO_GEOMETRY_KEY, expected_ndim=1)
            if geometry.shape != (2,):
                raise ValueError(f"H3 {H3_VIDEO_GEOMETRY_KEY} must contain latent height and width")
            latent_frames = 0
            if "geometry" not in static:
                static["geometry"] = tuple(int(value) for value in geometry.detach().cpu())
            latent_height, latent_width = static["geometry"]
            video_width = config.in_channels * int(np.prod(patch_size))
            video_rows = torch.empty((1, 0, video_width), device=model_device, dtype=present.dtype)
        else:
            video_rows = patchify_video_latents(video_hidden_states, patch_size)
            _, _, latent_frames, latent_height, latent_width = video_hidden_states.shape
        if audio_hidden_states is None:
            audio_rows = torch.empty((1, 0, config.audio_in_channels), device=model_device, dtype=present.dtype)
            num_audio_latents = 0
        else:
            audio_rows = pack_audio_latents(audio_hidden_states)
            num_audio_latents = int(audio_hidden_states.shape[-1])
        one_frame_target, one_frame_control_indices, one_frame_rows = self._one_frame_cache(
            batch,
            latent_frames=latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            patch_size=patch_size,
            device=model_device,
            dtype=present.dtype,
        )
        # A cached scalar is the single-target placement, a cached tuple one
        # signed index per target slot.
        one_frame_target_index = one_frame_target if isinstance(one_frame_target, int) else None
        one_frame_target_indices = one_frame_target if isinstance(one_frame_target, tuple) else None
        one_frame_placed = one_frame_target is not None
        if one_frame_control_indices and (self.mode != "fl2va" or task != "fl2va"):
            raise ValueError("H3 timed one-frame controls require FL2VA training and --task fl2va text caches")
        if one_frame_placed and (condition_video_anchors or guide_geometries or extension_video_frames or extension_audio_latents):
            raise ValueError("H3 one-frame timing cannot be combined with video keyframes, guides, or extension")
        # A route without DiT rows emits no control rows, but the controls keep
        # their part in the slot placement, so the retained rows never move.
        one_frame_placement_indices: tuple[int, ...] = ()
        if one_frame_placed and not dit_rows_kept:
            if one_frame_target_indices is not None:
                one_frame_placement_indices = tuple(one_frame_control_indices)
            one_frame_control_indices, one_frame_rows = (), None

        def packed_layout(builder, *args, **kwargs):
            if "layout" not in static:
                cpu = builder(*args, **kwargs)
                static["layout"] = cpu, cpu.on_device(model_device), bool((cpu.token_tags < 0).any())
            return static["layout"]

        if self.mode in ("ref2va", "ref2va_omni"):
            references, reference_video, reference_audio = self._reference_cache(
                batch,
                patch_size=patch_size,
                video_width=video_rows.shape[-1],
                audio_width=audio_rows.shape[-1],
                device=model_device,
                dtype=video_rows.dtype,
                reference_modality=reference_modality,
                static=static,
            )
            # Only the selected references determine what Qwen should see. An
            # AV video becomes audio-only before any route discards DiT rows.
            if text_only_ref2va and any(ref.kind != int(H3ReferenceKind.AUDIO) for ref in references):
                raise ValueError("MiniMax H3 Ref2VA training requires a reference presentation; re-cache with --task ref2va")
            reserved_reference_time = 0.0
            if not dit_rows_kept:
                # The references keep their rotary span, so the target starts
                # where it starts under the dual route.
                reserved_reference_time = reference_time_span(references)
                references = ()
                reference_video = reference_video.new_empty((0, reference_video.shape[-1]))
                reference_audio = reference_audio.new_empty((0, reference_audio.shape[-1]))
            observed_aligned_guides = sum(reference.aligned_to_target for reference in references)
            if observed_aligned_guides != aligned_guide_count:
                raise ValueError(
                    "H3 latent and text caches disagree about aligned external guides; re-cache both latents and conditioning"
                )
            layout, device_layout, has_padding = packed_layout(
                build_ref2va_packed_sequence,
                text_tags,
                references,
                num_latent_frames=latent_frames,
                latent_height=latent_height,
                latent_width=latent_width,
                num_audio_latents=num_audio_latents,
                pad_text_rows_to=text_rows_padded_to,
                patch_size=patch_size,
                keyframe_anchors=condition_video_anchors,
                guides=guide_geometries,
                spatial_density_scale=spatial_density_scale,
                one_frame_target_index=one_frame_target_index,
                one_frame_target_indices=one_frame_target_indices,
                **({"reserved_reference_time": reserved_reference_time} if reserved_reference_time else {}),
            )
            original_shape = None
            if self.ref_compression is not None:
                original_shape = reference_video.shape
                if getattr(transformer, "reference_sparse_config", None) is not None:
                    raise ValueError("Reference sparse attention cannot use compressed Ref2VA rows")
                if per_presentation_tags is not None and self.ref_compression.qwen < 1:
                    visual = text_tags == int(MiniMaxH3TokenTag.VIDEO)
                    if any(not torch.equal(tags == int(MiniMaxH3TokenTag.VIDEO), visual) for tags in per_presentation_tags):
                        raise H3PairedConditioningUnsupportedError("Different visual spans require sequential teachers")
                # The static entry belongs to the original geometry. Recompute
                # choices from fresh payloads even when that entry is reused.
                device_layout, text_hidden, reference_video, text_ids = compress_ref2va(
                    device_layout, text_hidden, reference_video, references, patch_size, self.ref_compression, cpu_layout=layout
                )
                layout = device_layout
                if text_ids is not None:
                    if text_rows_padded_to is not None:
                        text_rows_padded_to -= text_tags.numel() - text_ids.numel()
                    if per_presentation_tags is not None:
                        per_presentation_tags = [tags[text_ids.to(tags.device)] for tags in per_presentation_tags]
            condition_video_timestep = torch.maximum(
                video_timestep.reshape(1).to(model_device, torch.float32),
                torch.tensor([0.999], device=model_device),
            )
            if reference_video.numel():
                reference_video = _add_condition_video_noise(reference_video, original_shape=original_shape)
                video_rows = torch.cat((reference_video[None], video_rows), dim=1)
            if condition_video_anchors:
                if extension_video_context is None:
                    raise ValueError("H3 keyframe conditioning requires the clean guide latents")
                guide_video = patchify_video_latents(extension_video_context, patch_size)
                expected_guide_rows = layout.num_condition_video_rows - int(reference_video.shape[0])
                if guide_video.shape[1] != expected_guide_rows:
                    raise ValueError(
                        f"H3 keyframe conditioning produced {guide_video.shape[1]} rows, expected {expected_guide_rows}"
                    )
                guide_video = _add_condition_video_noise(guide_video)
                reference_rows = int(reference_video.shape[0])
                video_rows = torch.cat((video_rows[:, :reference_rows], guide_video, video_rows[:, reference_rows:]), dim=1)
            explicit_video = [patchify_video_latents(value, patch_size) for value in guide_video_latents]
            explicit_audio = [pack_audio_latents(value) for value in guide_audio_latents]
            expected_video_streams = sum(geometry.num_video_latents > 0 for geometry in guide_geometries)
            expected_audio_streams = sum(geometry.num_audio_latents > 0 for geometry in guide_geometries)
            if len(explicit_video) != expected_video_streams or len(explicit_audio) != expected_audio_streams:
                raise ValueError("H3 guide geometry and supplied guide streams do not match")
            if explicit_video:
                guide_video = torch.cat(explicit_video, dim=1)
                rows_per_frame = (latent_height // patch_size[1]) * (latent_width // patch_size[2])
                expected_rows = sum(geometry.num_video_rows(rows_per_frame) for geometry in guide_geometries)
                if guide_video.shape[1] != expected_rows:
                    raise ValueError(f"H3 guide video produced {guide_video.shape[1]} rows, expected {expected_rows}")
                guide_video = _add_condition_video_noise(guide_video)
                reference_rows = int(reference_video.shape[0])
                legacy_rows = layout.num_condition_video_rows - reference_rows - expected_rows
                insert_at = reference_rows + legacy_rows
                video_rows = torch.cat((video_rows[:, :insert_at], guide_video, video_rows[:, insert_at:]), dim=1)
            guide_audio_rows = torch.cat(explicit_audio, dim=1) if explicit_audio else None
            if guide_audio_rows is not None:
                expected_rows = sum(geometry.num_audio_rows for geometry in guide_geometries)
                if guide_audio_rows.shape[1] != expected_rows:
                    raise ValueError(f"H3 guide audio produced {guide_audio_rows.shape[1]} rows, expected {expected_rows}")
            audio_parts = []
            if reference_audio.numel():
                audio_parts.append(reference_audio[None])
            if guide_audio_rows is not None:
                audio_parts.append(guide_audio_rows)
            audio_parts.append(audio_rows)
            audio_rows = torch.cat(audio_parts, dim=1)
            # Every offset below is read from this step's layout: a per-step
            # reference-modality redraw changes how many conditioning rows the
            # sequence carries, and a zero-reference omni sample carries none at
            # all, in which case the target block starts at row zero exactly as
            # it does under T2VA.
            condition_video_rows = layout.num_condition_video_rows
            condition_audio_rows = layout.num_condition_audio_rows
            observed_video_timestep = condition_video_timestep
            observed_audio_timestep = torch.ones(1, device=model_device)
            row_video_timestep = video_timestep
            row_audio_timestep = audio_timestep
            per_row = False

            if extension_video_frames:
                if extension_video_frames >= latent_frames:
                    raise ValueError(
                        f"H3 video extension needs a shorter context than the target: "
                        f"{extension_video_frames} of {latent_frames} latent frames"
                    )
                if extension_video_context is None:
                    raise ValueError("H3 conditioning anchors require the clean context latents")
                context_video_rows = patchify_video_latents(extension_video_context, patch_size)
                context_video_rows = _add_condition_video_noise(context_video_rows)
                video_rows, row_video_timestep = _observe_leading_video_rows(
                    video_rows,
                    context_video_rows,
                    condition_rows=condition_video_rows,
                    base_timestep=video_timestep,
                    observed_timestep=observed_video_timestep,
                )
                per_row = True
            if extension_audio_latents:
                if extension_audio_latents >= num_audio_latents:
                    raise ValueError(
                        f"H3 audio extension needs a shorter context than the target: "
                        f"{extension_audio_latents} of {num_audio_latents} audio latents"
                    )
                if extension_audio_context is None:
                    raise ValueError("H3 audio extension requires the clean context latents")
                audio_rows, row_audio_timestep = _observe_leading_audio_rows(
                    audio_rows,
                    pack_audio_latents(extension_audio_context),
                    condition_rows=condition_audio_rows,
                    num_audio_latents=num_audio_latents,
                    context_latents=extension_audio_latents,
                    base_timestep=audio_timestep,
                    observed_timestep=observed_audio_timestep,
                )
                per_row = True

            if video_row_schedule is not None:
                target_rows = video_rows.shape[1] - condition_video_rows
                if video_row_schedule.numel() != target_rows:
                    raise ValueError(
                        f"H3 per-row video timesteps have {video_row_schedule.numel()} entries for {target_rows} target rows"
                    )
                row_video_timestep = video_row_schedule.to(device=model_device, dtype=torch.float32)
                per_row = True

            if observed_video_rows is not None:
                if clean_video_latents is None:
                    raise ValueError("H3 masked conditioning requires the clean video latents")
                clean_rows = patchify_video_latents(clean_video_latents, patch_size)
                clean_rows = _add_condition_video_noise(clean_rows)
                video_rows, row_video_timestep = _pin_observed_rows(
                    video_rows,
                    clean_rows,
                    observed_video_rows,
                    condition_rows=condition_video_rows,
                    base_timestep=video_timestep,
                    observed_timestep=observed_video_timestep,
                    modality="video",
                )
                per_row = True
            if observed_audio_rows is not None:
                if clean_audio_latents is None:
                    raise ValueError("H3 masked conditioning requires the clean audio latents")
                audio_rows, row_audio_timestep = _pin_observed_rows(
                    audio_rows,
                    pack_audio_latents(clean_audio_latents),
                    observed_audio_rows,
                    condition_rows=condition_audio_rows,
                    base_timestep=audio_timestep,
                    observed_timestep=observed_audio_timestep,
                    modality="audio",
                )
                per_row = True

            timestep, timestep_indices = build_row_timesteps(
                device_layout if row_video_timestep.device == model_device else layout,
                row_video_timestep,
                row_audio_timestep,
                condition_video_timestep,
                torch.ones(1, device=model_device),
                per_row_timesteps=per_row,
            )
            if getattr(transformer, "reference_sparse_config", None) is not None:
                visual_references = tuple(reference for reference in references if reference.kind != int(H3ReferenceKind.AUDIO))
                if not visual_references:
                    raise ValueError("H3 sparse reference training requires at least one visual reference")
                reference_rows = sum(reference.num_video_rows(patch_size) for reference in visual_references)
                if reference_rows != layout.num_condition_video_rows:
                    raise ValueError("H3 sparse reference training cannot combine reference routing with other visual guides")
                sparse_config = transformer.reference_sparse_config
                visual_indices = layout.video_indices[:reference_rows]
                expected = torch.arange(
                    int(visual_indices[0]), int(visual_indices[0]) + visual_indices.numel(), dtype=visual_indices.dtype
                )
                if not torch.equal(visual_indices, expected):
                    is_visual_reference = torch.zeros(layout.sequence_length, dtype=torch.bool)
                    is_visual_reference[visual_indices] = True
                    permutation = torch.cat((visual_indices, torch.arange(layout.sequence_length)[~is_visual_reference]))
                    if "permuted" not in static:
                        permuted = permute_packed_sequence(layout, permutation)
                        static["permuted"] = permuted, permuted.on_device(model_device), permutation.to(model_device)
                    layout, device_layout, device_permutation = static["permuted"]
                    timestep_indices = timestep_indices.index_select(0, device_permutation.to(timestep_indices.device))
                    reference_start = 0
                else:
                    reference_start = int(visual_indices[0])

                frame_ids = []
                frame_cursor = 0
                for reference in visual_references:
                    rows_per_frame = (reference.latent_height // patch_size[1]) * (reference.latent_width // patch_size[2])
                    frame_ids.append(torch.arange(reference.num_latent_frames).repeat_interleave(rows_per_frame) + frame_cursor)
                    frame_cursor += reference.num_latent_frames + sparse_config.temporal_radius + 1
                frame_ids = torch.cat(frame_ids)
                router_blocks = math.ceil(frame_ids.numel() / sparse_config.router_block_size)
                padded_frame_ids = F.pad(
                    frame_ids,
                    (0, router_blocks * sparse_config.router_block_size - frame_ids.numel()),
                    value=int(frame_ids[-1]),
                ).unflatten(0, (router_blocks, sparse_config.router_block_size))
                reference_sparse_layout = H3ReferenceSparseLayout(
                    reference_start=reference_start,
                    reference_rows=reference_rows,
                    rows_per_frame=1,
                    block_first_frames=padded_frame_ids[:, 0].to(model_device),
                    block_last_frames=padded_frame_ids[:, -1].to(model_device),
                )
        elif task in ("i2va", "fl2va", "l2va"):
            anchors = {"i2va": ("first",), "fl2va": ("first", "last"), "l2va": ("last",)}[task]
            if one_frame_placed:
                if not one_frame_control_indices and dit_rows_kept:
                    raise ValueError("H3 one-frame FL2VA cache is missing ordered controls; re-cache latents")
                anchors = ()
            layout, device_layout, has_padding = packed_layout(
                build_t2va_packed_sequence,
                text_tags,
                num_latent_frames=latent_frames,
                latent_height=latent_height,
                latent_width=latent_width,
                num_audio_latents=num_audio_latents,
                pad_text_rows_to=text_rows_padded_to,
                patch_size=patch_size,
                keyframe_anchors=anchors,
                spatial_density_scale=spatial_density_scale,
                one_frame_target_index=one_frame_target_index,
                one_frame_control_indices=one_frame_control_indices if one_frame_placed else None,
                one_frame_target_indices=one_frame_target_indices,
                one_frame_placement_indices=one_frame_placement_indices,
            )
            keyframe_rows = (
                one_frame_rows
                if one_frame_placed
                else self._keyframe_cache(
                    batch,
                    anchors=anchors,
                    rows_per_anchor=layout.num_condition_video_rows // len(anchors),
                    row_width=video_rows.shape[-1],
                    device=model_device,
                    dtype=video_rows.dtype,
                )
            )
            # A route without DiT rows leaves a one-frame FL2VA sequence with no
            # condition rows at all; every other case prepends them as released.
            if keyframe_rows is not None:
                keyframe_rows = _add_condition_video_noise(keyframe_rows)
                video_rows = torch.cat((keyframe_rows[None], video_rows), dim=1)
            condition_video_timestep = torch.maximum(
                video_timestep.reshape(1).to(model_device, torch.float32),
                torch.tensor([0.999], device=model_device),
            )
            row_video_timestep = video_timestep
            if video_row_schedule is not None:
                target_rows = video_rows.shape[1] - layout.num_condition_video_rows
                if video_row_schedule.numel() != target_rows:
                    raise ValueError(
                        f"H3 per-row video timesteps have {video_row_schedule.numel()} entries for {target_rows} target rows"
                    )
                row_video_timestep = video_row_schedule.to(device=model_device, dtype=torch.float32)
            timestep, timestep_indices = build_row_timesteps(
                device_layout if row_video_timestep.device == model_device else layout,
                row_video_timestep,
                audio_timestep,
                condition_video_timestep,
                per_row_timesteps=video_row_schedule is not None,
            )
        else:
            # Extension observes a leading run of the target. The observed rows
            # must be the *clean* latents: the packed target rows are already
            # noised, so slicing them would present noise as context. The caller
            # supplies the clean span separately.
            if extension_video_frames and extension_video_frames >= latent_frames:
                raise ValueError(
                    f"H3 video extension needs a shorter context than the target: "
                    f"{extension_video_frames} of {latent_frames} latent frames"
                )
            if extension_audio_latents and extension_audio_latents >= num_audio_latents:
                raise ValueError(
                    f"H3 audio extension needs a shorter context than the target: "
                    f"{extension_audio_latents} of {num_audio_latents} audio latents"
                )
            # Extension observes a leading run; keyframe conditioning observes an
            # arbitrary set. Both present the same clean rows at the coordinates
            # of the frames they duplicate, so they share one path.
            anchors = condition_video_anchors or tuple(range(extension_video_frames))
            if anchors and extension_video_context is None:
                raise ValueError("H3 conditioning anchors require the clean context latents")
            # Anchors may be the released "first"/"last" tokens as well as latent
            # frame indices, so only the indices carry a range to check; the
            # packer validates the tokens themselves.
            if any(isinstance(anchor, int) and not 0 <= anchor < latent_frames for anchor in anchors):
                raise ValueError(f"H3 conditioning anchors must lie inside the {latent_frames} target latent frames")
            if len(set(anchors)) != len(anchors):
                raise ValueError("H3 conditioning anchors must be unique")
            if extension_audio_latents and extension_audio_context is None:
                raise ValueError("H3 audio extension requires the clean context latents")

            # condition_rows duplicates the observed span as extra clean rows,
            # generalizing the released keyframe contract. per_row_sigma instead
            # pins the observed rows inside the target block, which costs no
            # extra tokens but is not something the released weights have seen.
            duplicate_context = extension_route == "condition_rows" or bool(condition_video_anchors)
            context_video_rows = None
            context_audio_rows = None
            if anchors:
                context_video_rows = patchify_video_latents(extension_video_context, patch_size)
                context_video_rows = _add_condition_video_noise(context_video_rows)
            if extension_audio_latents:
                context_audio_rows = pack_audio_latents(extension_audio_context)

            layout, device_layout, has_padding = packed_layout(
                build_t2va_packed_sequence,
                text_tags,
                num_latent_frames=latent_frames,
                latent_height=latent_height,
                latent_width=latent_width,
                num_audio_latents=num_audio_latents,
                pad_text_rows_to=text_rows_padded_to,
                patch_size=patch_size,
                keyframe_anchors=anchors if duplicate_context else (),
                num_condition_audio_latents=extension_audio_latents if duplicate_context else 0,
                spatial_density_scale=spatial_density_scale,
                one_frame_target_index=one_frame_target_index,
                one_frame_target_indices=one_frame_target_indices,
            )
            condition_video_timestep = None
            condition_audio_timestep = None
            row_video_timestep = video_timestep
            row_audio_timestep = audio_timestep
            per_row = False
            observed_video_timestep = torch.maximum(
                video_timestep.reshape(1).to(model_device, torch.float32),
                torch.tensor([0.999], device=model_device),
            )
            observed_audio_timestep = torch.ones(1, device=model_device)

            if duplicate_context:
                if context_video_rows is not None:
                    video_rows = torch.cat((context_video_rows, video_rows), dim=1)
                    condition_video_timestep = observed_video_timestep
                if context_audio_rows is not None:
                    audio_rows = torch.cat((context_audio_rows, audio_rows), dim=1)
                    condition_audio_timestep = observed_audio_timestep
            else:
                if context_video_rows is not None:
                    video_rows, row_video_timestep = _observe_leading_video_rows(
                        video_rows,
                        context_video_rows,
                        condition_rows=layout.num_condition_video_rows,
                        base_timestep=video_timestep,
                        observed_timestep=observed_video_timestep,
                    )
                    per_row = True
                if context_audio_rows is not None:
                    audio_rows, row_audio_timestep = _observe_leading_audio_rows(
                        audio_rows,
                        context_audio_rows,
                        condition_rows=layout.num_condition_audio_rows,
                        num_audio_latents=num_audio_latents,
                        context_latents=extension_audio_latents,
                        base_timestep=audio_timestep,
                        observed_timestep=observed_audio_timestep,
                    )
                    per_row = True

            # A caller-supplied schedule gives every target video row its own
            # noise level, which the transformer already supports because it
            # selects modulation through timestep_indices. It covers the target
            # block alone, matching what build_row_timesteps assigns.
            if video_row_schedule is not None:
                target_rows = video_rows.shape[1] - layout.num_condition_video_rows
                if video_row_schedule.numel() != target_rows:
                    raise ValueError(
                        f"H3 per-row video timesteps have {video_row_schedule.numel()} entries for {target_rows} target rows"
                    )
                row_video_timestep = video_row_schedule.to(device=model_device, dtype=torch.float32)
                per_row = True

            # A conditioning mask observes an arbitrary subset rather than a
            # leading run, so it can only be expressed by pinning rows in place.
            if observed_video_rows is not None:
                if clean_video_latents is None:
                    raise ValueError("H3 masked conditioning requires the clean video latents")
                clean_rows = patchify_video_latents(clean_video_latents, patch_size)
                clean_rows = _add_condition_video_noise(clean_rows)
                video_rows, row_video_timestep = _pin_observed_rows(
                    video_rows,
                    clean_rows,
                    observed_video_rows,
                    condition_rows=layout.num_condition_video_rows,
                    base_timestep=video_timestep,
                    observed_timestep=observed_video_timestep,
                    modality="video",
                )
                per_row = True
            if observed_audio_rows is not None:
                if clean_audio_latents is None:
                    raise ValueError("H3 masked conditioning requires the clean audio latents")
                audio_rows, row_audio_timestep = _pin_observed_rows(
                    audio_rows,
                    pack_audio_latents(clean_audio_latents),
                    observed_audio_rows,
                    condition_rows=layout.num_condition_audio_rows,
                    base_timestep=audio_timestep,
                    observed_timestep=observed_audio_timestep,
                    modality="audio",
                )
                per_row = True

            timestep, timestep_indices = build_row_timesteps(
                device_layout if row_video_timestep.device == model_device else layout,
                row_video_timestep,
                row_audio_timestep,
                condition_video_timestep,
                condition_audio_timestep,
                per_row_timesteps=per_row,
            )
        crepa = getattr(transformer, "_h3_crepa_controller", None)
        if crepa is not None and video_hidden_states is not None:
            patch_h, patch_w = patch_size[-2:]
            target_video_indices = layout.video_indices[layout.num_condition_video_rows :]
            crepa.set_layout(
                target_video_indices,
                latent_frames,
                (latent_height // patch_h) * (latent_width // patch_w),
            )
        presentation_batch = text_hidden.shape[0]
        if presentation_batch > 1:
            # Both teachers see exactly the same stochastic reference/context
            # rows. Expanding after those rows are constructed preserves the
            # sequential path's fork_rng replay instead of drawing new noise for
            # the second presentation.
            video_rows = video_rows.expand(presentation_batch, -1, -1)
            audio_rows = audio_rows.expand(presentation_batch, -1, -1)

        def decode(output) -> H3ModelPrediction:
            target_video = output.video[:, layout.num_condition_video_rows :]
            target_audio = output.audio[:, layout.num_condition_audio_rows :]
            video = (
                unpatchify_video_tokens(
                    target_video,
                    latent_shape=(config.in_channels, latent_frames, latent_height, latent_width),
                    patch_size=patch_size,
                )
                if video_hidden_states is not None
                else None
            )
            audio = (
                unpack_audio_tokens(target_audio, num_audio_latents=num_audio_latents) if audio_hidden_states is not None else None
            )
            return H3ModelPrediction(video=video, audio=audio)

        padded_text_hidden = text_hidden
        if text_rows_padded_to is not None:
            pad_target = int(text_rows_padded_to)
            token_count = padded_text_hidden.shape[1]
            if pad_target < token_count:
                raise ValueError(
                    f"H3 text padding target {pad_target} is below the item's {token_count} text tokens; "
                    "a micro-batch must pad to the batch maximum"
                )
            if pad_target > token_count:
                filler = padded_text_hidden.new_zeros(
                    (padded_text_hidden.shape[0], pad_target - token_count, padded_text_hidden.shape[-1])
                )
                padded_text_hidden = torch.cat((padded_text_hidden, filler), dim=1)
        token_tags_out = device_layout.token_tags
        has_padding_out = has_padding
        if per_presentation_tags is not None:
            paired_token_tags = device_layout.token_tags.unsqueeze(0).repeat(presentation_batch, 1)
            for row_idx, pres_tags in enumerate(per_presentation_tags):
                paired_token_tags[row_idx, : pres_tags.shape[0]] = pres_tags.to(
                    device=paired_token_tags.device, dtype=paired_token_tags.dtype
                )
            token_tags_out = paired_token_tags
            has_padding_out = has_padding or any(bool((pres_tags < 0).any()) for pres_tags in per_presentation_tags)
        return _PreparedTrainingForward(
            kwargs={
                "video_hidden_states": video_rows,
                "audio_hidden_states": audio_rows,
                "encoder_hidden_states": padded_text_hidden.to(model_device),
                "timestep": timestep.to(model_device),
                "timestep_indices": timestep_indices.to(model_device),
                "token_tags": token_tags_out,
                # Resolved from the packer's CPU-side tags so ``_prepare`` does
                # not pay a device round-trip for a predicate the host already
                # knows; with text padding active it is True exactly for the
                # items whose prompt fell short of the batch maximum.
                "token_tags_have_padding": has_padding_out,
                "position_ids": device_layout.position_ids,
                "video_indices": device_layout.video_indices,
                "audio_indices": device_layout.audio_indices,
                "text_indices": device_layout.text_indices,
                "reference_sparse_layout": reference_sparse_layout,
            },
            decode=decode,
            text_source=padded_text_hidden,
        )

    def _one_frame_cache(self, batch, *, latent_frames, latent_height, latent_width, patch_size, device, dtype):
        """Read ordered image controls without assigning video endpoint roles."""
        control_keys = [key for key in batch if key.startswith("latents_cond_")]
        has_target = H3_ONE_FRAME_TARGET_INDEX_KEY in batch
        has_slots = H3_ONE_FRAME_TARGET_INDICES_KEY in batch
        if not has_target and not has_slots:
            if control_keys or H3_ONE_FRAME_CONTROL_INDICES_KEY in batch:
                raise ValueError("H3 one-frame cache lacks target timing; re-cache latents")
            return None, (), None
        if has_target and has_slots:
            raise ValueError("H3 one-frame cache carries both a target index and target slot indices; re-cache latents")
        if any(key.startswith(("latents_first", "latents_last")) for key in batch) or H3_KEYFRAME_VIDEO_ROWS_KEY in batch:
            raise ValueError("H3 legacy one-frame endpoint cache is unsupported; re-cache latents")
        if has_slots:
            # The slot form carries signed indices, one per target latent frame.
            slots = self._one_conditioning_item(batch, H3_ONE_FRAME_TARGET_INDICES_KEY, expected_ndim=1)
            if slots.dtype != torch.int64 or slots.numel() == 0:
                raise ValueError("H3 one-frame target slot indices must be a non-empty int64 vector")
            if latent_frames != slots.numel():
                raise ValueError(
                    f"H3 one-frame cache has {slots.numel()} target slots but {latent_frames} target latent frames; re-cache latents"
                )
            target: int | tuple[int, ...] = tuple(int(value) for value in slots)
        else:
            if latent_frames != 1:
                raise ValueError("H3 one-frame cache requires exactly one target latent frame")
            scalar = self._one_conditioning_item(batch, H3_ONE_FRAME_TARGET_INDEX_KEY, expected_ndim=0)
            if scalar.dtype != torch.int64 or int(scalar) < 0:
                raise ValueError("H3 one-frame target index must be a non-negative int64 scalar")
            target = int(scalar)
        if H3_ONE_FRAME_CONTROL_INDICES_KEY not in batch:
            if control_keys:
                raise ValueError("H3 one-frame controls lack time indices; re-cache latents")
            return target, (), None
        indices = self._one_conditioning_item(batch, H3_ONE_FRAME_CONTROL_INDICES_KEY, expected_ndim=1)
        if indices.dtype != torch.int64 or (not has_slots and bool((indices < 0).any())):
            raise ValueError("H3 one-frame control indices must be non-negative int64 values")
        expected_keys = [f"latents_cond_{index:03d}" for index in range(indices.numel())]
        if set(control_keys) != set(expected_keys) or any(
            re.fullmatch(r"latents_cond_\d{3,}", key) is None for key in control_keys
        ):
            raise ValueError("H3 one-frame control slots must be contiguous and match the control indices; re-cache latents")
        rows = []
        for key in expected_keys:
            latent = self._one_conditioning_item(batch, key, expected_ndim=4)
            if latent.shape != (VIDEO_LATENT_CHANNELS, 1, latent_height, latent_width):
                raise ValueError("H3 one-frame control latents must match the target canvas and contain one frame")
            rows.append(patchify_video_latents(latent[None].to(device=device, dtype=dtype), patch_size)[0])
        return target, tuple(int(value) for value in indices), torch.cat(rows) if rows else None

    def _keyframe_cache(
        self,
        batch: dict,
        *,
        anchors: tuple[str, ...],
        rows_per_anchor: int,
        row_width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        rows = self._one_conditioning_item(batch, H3_KEYFRAME_VIDEO_ROWS_KEY, expected_ndim=2)
        expected_all_rows = 2 * rows_per_anchor
        if rows.shape != (expected_all_rows, row_width):
            raise ValueError(f"H3 keyframe cache has shape {tuple(rows.shape)}, expected {(expected_all_rows, row_width)}")
        chunks = rows.split(rows_per_anchor)
        selected = torch.cat(tuple(chunks[0 if anchor == "first" else 1] for anchor in anchors))
        return selected.to(device=device, dtype=dtype)

    def _cached_reference_kinds(self, batch: dict) -> torch.Tensor | None:
        """Peek at the cached reference kinds without unpacking the whole bundle."""
        if H3_TEACHER_REFERENCE_VIDEO_KEY in batch:
            return torch.tensor([int(H3ReferenceKind.VIDEO)], dtype=torch.long)
        suffix = reference_key_suffix(
            self.reference_image_short_edge,
            self.reference_image_size_mode,
            self.reference_image_max_pixels,
            self.reference_video_short_edge,
            self.reference_video_max_pixels,
            self.reference_video_fps,
        )
        kinds_key = f"{H3_REFERENCE_KINDS_KEY}{suffix}"
        if kinds_key not in batch:
            return None
        kinds = self._one_conditioning_item(batch, kinds_key, expected_ndim=1).to(torch.long)
        return kinds if kinds.numel() else None

    def _reference_cache(
        self,
        batch: dict,
        *,
        patch_size: tuple[int, int, int],
        video_width: int,
        audio_width: int,
        device: torch.device,
        dtype: torch.dtype,
        reference_modality: Literal["av", "video", "audio"] = "av",
        static: dict | None = None,
    ) -> tuple[tuple[MiniMaxH3ReferenceGeometry, ...], torch.Tensor, torch.Tensor]:
        if H3_TEACHER_REFERENCE_VIDEO_KEY in batch:
            if reference_modality != "av":
                raise ValueError("H3 self-reference teacher requires the complete video/audio reference")

            def clean_target(key: str, ndim: int) -> torch.Tensor | None:
                value = batch.get(key)
                if value is None:
                    return None
                if isinstance(value, (list, tuple)):
                    if len(value) != 1:
                        raise ValueError(f"H3 {key} requires one batch item")
                    value = value[0]
                if not isinstance(value, torch.Tensor):
                    raise TypeError(f"H3 {key} must be a tensor")
                if value.ndim == ndim + 1 and value.shape[0] == 1:
                    value = value[0]
                if value.ndim != ndim:
                    raise ValueError(f"H3 {key} must have {ndim} dimensions per item")
                return value.detach().to(device=device, dtype=dtype)

            video = clean_target(H3_TEACHER_REFERENCE_VIDEO_KEY, 4)
            audio = clean_target(H3_TEACHER_REFERENCE_AUDIO_KEY, 3)
            if video is None or video.shape[-3] < 1:
                raise ValueError("H3 self-reference teacher requires clean video target latents")
            if video.shape[0] * int(np.prod(patch_size)) != video_width:
                raise ValueError("H3 self-reference video channels do not match the target")
            video_rows = patchify_video_latents(video[None], patch_size)[0]
            if audio is None:
                audio_rows = torch.empty((0, audio_width), device=device, dtype=dtype)
                audio_length = 0
            else:
                if audio.shape[0] != AUDIO_CHANNELS or audio.shape[1] != audio_width:
                    raise ValueError("H3 self-reference audio channels do not match the target")
                audio_rows = pack_audio_latents(audio[None])[0]
                audio_length = int(audio.shape[-1])
            reference = MiniMaxH3ReferenceGeometry(
                kind=int(H3ReferenceKind.VIDEO),
                num_latent_frames=int(video.shape[-3]),
                latent_height=int(video.shape[-2]),
                latent_width=int(video.shape[-1]),
                num_audio_latents=audio_length,
            )
            return (reference,), video_rows, audio_rows

        suffix = reference_key_suffix(
            self.reference_image_short_edge,
            self.reference_image_size_mode,
            self.reference_image_max_pixels,
            self.reference_video_short_edge,
            self.reference_video_max_pixels,
            self.reference_video_fps,
        )
        kinds_key = f"{H3_REFERENCE_KINDS_KEY}{suffix}"
        video_shapes_key = f"{H3_REFERENCE_VIDEO_SHAPES_KEY}{suffix}"
        audio_lengths_key = f"{H3_REFERENCE_AUDIO_LENGTHS_KEY}{suffix}"
        aligned_key = f"{H3_REFERENCE_ALIGNED_KEY}{suffix}"
        source_fps_key = f"{H3_REFERENCE_VIDEO_SOURCE_FPS_KEY}{suffix}"
        video_rows_key = f"{H3_REFERENCE_VIDEO_ROWS_KEY}{suffix}"
        audio_rows_key = f"{H3_REFERENCE_AUDIO_ROWS_KEY}{suffix}"
        reference_keys = {kinds_key, video_shapes_key, audio_lengths_key, video_rows_key, audio_rows_key}
        present_keys = reference_keys.intersection(batch)
        if not present_keys:
            if self.mode != "ref2va_omni":
                raise KeyError(f"MiniMax H3 Ref2VA training cache is missing {kinds_key}")
            return (
                (),
                torch.empty((0, video_width), device=device, dtype=dtype),
                torch.empty((0, audio_width), device=device, dtype=dtype),
            )
        if present_keys != reference_keys:
            missing = ", ".join(sorted(reference_keys - present_keys))
            raise KeyError(f"H3 Ref2VA cache has a partial reference bundle; missing {missing}")
        video_rows = self._one_conditioning_item(batch, video_rows_key, expected_ndim=2)
        audio_rows = self._one_conditioning_item(batch, audio_rows_key, expected_ndim=2)
        if static is None:
            static = {}
        if "references" not in static:
            static["references"] = self._reference_plan(
                batch, patch_size, reference_modality, kinds_key, video_shapes_key, audio_lengths_key, aligned_key, source_fps_key
            )
        references, expected_video_rows, expected_audio_rows, video_slices, audio_slices = static["references"]
        if video_rows.shape != (expected_video_rows, video_width):
            raise ValueError(
                f"H3 Ref2VA video cache has shape {tuple(video_rows.shape)}, expected {(expected_video_rows, video_width)}"
            )
        if audio_rows.shape != (expected_audio_rows, audio_width):
            raise ValueError(
                f"H3 Ref2VA audio cache has shape {tuple(audio_rows.shape)}, expected {(expected_audio_rows, audio_width)}"
            )
        if reference_modality != "av":
            video_rows = (
                torch.cat([video_rows[s] for s in video_slices]) if video_slices else video_rows.new_empty((0, video_width))
            )
            audio_rows = (
                torch.cat([audio_rows[s] for s in audio_slices]) if audio_slices else audio_rows.new_empty((0, audio_width))
            )
        return references, video_rows.to(device=device, dtype=dtype), audio_rows.to(device=device, dtype=dtype)

    def _reference_plan(
        self, batch, patch_size, reference_modality, kinds_key, video_shapes_key, audio_lengths_key, aligned_key, source_fps_key
    ):
        kinds = self._one_conditioning_item(batch, kinds_key, expected_ndim=1).to(torch.long)
        video_shapes = self._one_conditioning_item(batch, video_shapes_key, expected_ndim=2).to(torch.long)
        audio_lengths = self._one_conditioning_item(batch, audio_lengths_key, expected_ndim=1).to(torch.long)
        if aligned_key in batch:
            aligned = self._one_conditioning_item(batch, aligned_key, expected_ndim=1).to(torch.bool)
            if aligned.shape != kinds.shape:
                raise ValueError("H3 Ref2VA cache has inconsistent aligned-reference metadata")
        else:
            # Caches without aligned-guide metadata retain ordinary reference packing.
            aligned = torch.zeros_like(kinds, dtype=torch.bool)
        if video_shapes.shape != (kinds.numel(), 3) or audio_lengths.shape != kinds.shape:
            raise ValueError("H3 Ref2VA cache has inconsistent reference metadata")
        kind_values = kinds.detach().cpu().tolist()
        shape_values = video_shapes.detach().cpu().tolist()
        audio_length_values = audio_lengths.detach().cpu().tolist()
        aligned_values = aligned.detach().cpu().tolist()
        strides = [1.0] * len(kind_values)
        use_stride = getattr(self, "reference_video_stride_rope", False) and reference_modality != "audio"
        strided_indices = [
            i for i, (kind, is_aligned) in enumerate(zip(kind_values, aligned_values)) if kind == 1 and not is_aligned
        ]
        if use_stride and strided_indices:
            if source_fps_key not in batch:
                raise ValueError("H3 reference-video stride RoPE requires source fps metadata; re-cache reference latents")
            source_rates = self._one_conditioning_item(batch, source_fps_key, expected_ndim=1)
            if source_rates.shape != kinds.shape:
                raise ValueError("H3 Ref2VA cache has inconsistent reference source fps metadata")
            rates = source_rates.detach().cpu().tolist()
            for index in strided_indices:
                strides[index] = reference_video_rope_stride(self.reference_video_fps, float(rates[index]))
        references = tuple(
            MiniMaxH3ReferenceGeometry(
                kind=int(kind),
                num_latent_frames=int(shape[0]),
                latent_height=int(shape[1]),
                latent_width=int(shape[2]),
                num_audio_latents=int(audio_length),
                aligned_to_target=bool(is_aligned),
                video_time_stride=stride,
            )
            for kind, shape, audio_length, is_aligned, stride in zip(
                kind_values, shape_values, audio_length_values, aligned_values, strides
            )
        )
        expected_video_rows = sum(reference.num_video_rows(patch_size) for reference in references)
        expected_audio_rows = sum(reference.num_audio_rows for reference in references)
        selected_video_rows = []
        selected_audio_rows = []
        if reference_modality != "av":
            selected_references = []
            video_offset = audio_offset = 0
            for reference in references:
                video_count = reference.num_video_rows(patch_size)
                audio_count = reference.num_audio_rows
                video_chunk = slice(video_offset, video_offset + video_count)
                audio_chunk = slice(audio_offset, audio_offset + audio_count)
                video_offset += video_count
                audio_offset += audio_count
                kind = reference_variant_kind(H3ReferenceKind(reference.kind), reference_modality, has_audio=audio_count > 0)
                if kind is None:
                    continue
                if kind is H3ReferenceKind.AUDIO:
                    selected_references.append(
                        MiniMaxH3ReferenceGeometry(kind=int(kind), num_audio_latents=reference.num_audio_latents)
                    )
                    selected_audio_rows.append(audio_chunk)
                else:
                    selected_references.append(replace(reference, num_audio_latents=0))
                    selected_video_rows.append(video_chunk)
            references = tuple(selected_references)
            # Mirrors ``reference_modality_variant``: an audio-only survivor set
            # is legal, an empty one is not -- it would silently degrade the
            # sample to T2VA while the cached variant text still says Ref2VA.
            if not references:
                raise ValueError(f"H3 stochastic {reference_modality}-reference variant keeps no reference")
        return references, expected_video_rows, expected_audio_rows, selected_video_rows, selected_audio_rows

    @staticmethod
    def _one_conditioning_item(batch: dict, key: str, *, expected_ndim: int) -> torch.Tensor:
        if key not in batch:
            raise KeyError(f"MiniMax H3 training cache is missing {key}")
        value = batch[key]
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise ValueError(f"H3 {key} must contain exactly one batch item")
            value = value[0]
        elif isinstance(value, torch.Tensor) and value.ndim == expected_ndim + 1 and value.shape[0] == 1:
            value = value[0]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"H3 {key} must be a tensor or one-element tensor sequence")
        if value.ndim != expected_ndim:
            raise ValueError(f"H3 {key} must have {expected_ndim} dimensions after selecting one batch item")
        return value


class _NativeLatentEncoder:
    def __init__(
        self,
        video_encoder: torch.nn.Module | None,
        audio_encoder: torch.nn.Module | None,
        output_dtype: torch.dtype,
        reference_image_short_edge: int = REFERENCE_IMAGE_SHORT_EDGE,
        reference_image_size_mode: str = REFERENCE_IMAGE_SIZE_MODE,
        reference_image_max_pixels: int = 0,
        reference_video_short_edge: int = REFERENCE_VIDEO_SHORT_EDGE,
        reference_video_max_pixels: int = REFERENCE_VIDEO_MAX_PIXELS,
        reference_video_fps: float = REFERENCE_VIDEO_FPS,
        loss_mask_pooling: str = "max",
        video_vae_chunk_cache_dir: Path | None = None,
    ) -> None:
        if video_encoder is not None and video_vae_chunk_cache_dir is not None:
            from musubi_tuner.minimax_h3.video_vae_chunk_cache import VideoVAEChunkCache

            video_encoder.chunk_cache = VideoVAEChunkCache(video_vae_chunk_cache_dir)
        self.video_encoder = video_encoder
        self.audio_encoder = audio_encoder
        self.output_dtype = output_dtype
        self.reference_image_short_edge = reference_image_short_edge
        self.reference_image_size_mode = reference_image_size_mode
        self.reference_image_max_pixels = reference_image_max_pixels
        self.reference_video_short_edge = reference_video_short_edge
        self.reference_video_max_pixels = reference_video_max_pixels
        self.reference_video_fps = reference_video_fps
        if loss_mask_pooling not in {"max", "average", "nearest"}:
            raise ValueError(f"unsupported H3 loss mask pooling: {loss_mask_pooling}")
        self.loss_mask_pooling = loss_mask_pooling

    @staticmethod
    def _target_asset(item: Any):
        assets = getattr(item, "h3_media_assets", ())
        targets = [
            asset
            for asset in assets
            if asset.role == "target" and asset.modality in {MediaModality.IMAGE, MediaModality.VIDEO, MediaModality.AUDIO}
        ]
        if len(targets) != 1:
            raise ValueError(f"H3 item {item.item_key!r} must have one attached target image, video, or audio clip")
        return targets[0]

    def _video_pixels(self, content: np.ndarray) -> torch.Tensor:
        if self.video_encoder is None:
            raise ValueError("MiniMax H3 visual latent caching requires --vae")
        if not isinstance(content, np.ndarray):
            raise TypeError("MiniMax H3 latent caching requires a numpy image or video array")
        if content.ndim == 3:
            content = content[None]
        if content.ndim != 4 or content.shape[-1] != 3:
            raise ValueError(f"H3 video content must have shape [F, H, W, 3], got {content.shape}")
        pixels = torch.from_numpy(np.array(content, copy=True, order="C")).permute(3, 0, 1, 2).unsqueeze(0)
        device = next(self.video_encoder.parameters()).device
        weight_dtype = next(self.video_encoder.parameters()).dtype
        pixels = pixels.to(device=device, dtype=torch.float32).div_(255.0)
        pixel_mean = pixels.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
        pixel_std = pixels.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
        return ((pixels - pixel_mean) / pixel_std).to(weight_dtype)

    def _encode_video(self, content: np.ndarray, *, is_image: bool) -> torch.Tensor:
        pixels = self._video_pixels(content)
        with torch.inference_mode():
            encode = self.video_encoder.encode_image if is_image else self.video_encoder.encode
            return encode(pixels)[0].to(self.output_dtype)

    def _video_loss_mask(self, item: Any, latent_shape: tuple[int, int, int]) -> torch.Tensor | None:
        content = getattr(item, "loss_mask_content", None)
        if content is None:
            return None
        mask = torch.as_tensor(np.asarray(content), dtype=torch.float32)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim != 3:
            raise ValueError(f"H3 loss mask must have pixel shape [frames, height, width], got {tuple(mask.shape)}")
        if mask.numel() and float(mask.max()) > 1.0:
            mask = mask / 255.0
        pixel_frames = int(mask.shape[0])
        latent_frames, latent_height, latent_width = latent_shape
        if latent_frames == 1:
            chunks = ((0, pixel_frames, 1),)
        else:
            if pixel_frames < 5 or (pixel_frames - 5) % 17:
                raise ValueError(f"H3 loss mask has {pixel_frames} frames, which is outside the 17n+5 video grid")
            temporal_blocks = (pixel_frames - 5) // 17
            expected_latents = 2 + 5 * temporal_blocks
            if latent_frames != expected_latents:
                raise ValueError(
                    f"H3 loss mask has {pixel_frames} frames for {latent_frames} video latents; "
                    f"expected {expected_latents} latent frames"
                )
            chunks = ((0, 5, 2),) + tuple((5 + 17 * index, 5 + 17 * (index + 1), 5) for index in range(temporal_blocks))
        pooled = []
        for start, end, output_frames in chunks:
            if end <= start:
                raise ValueError("H3 loss mask contains no frames")
            source = mask[start:end][None, None]
            size = (output_frames, latent_height, latent_width)
            if self.loss_mask_pooling == "nearest":
                reduced = F.interpolate(source, size=size, mode="nearest-exact")
            elif self.loss_mask_pooling == "average":
                reduced = F.adaptive_avg_pool3d(source, size)
            else:
                reduced = F.adaptive_max_pool3d(source, size)
            pooled.append(reduced[0, 0])
        # Keep authored grayscale values as continuous loss weights.  Binary
        # masks remain exactly 0/1, while grey pixels can softly suppress a
        # region without turning every non-zero value into full-strength loss.
        return torch.cat(pooled).clamp_(0.0, 1.0).to(dtype=torch.float32)

    def _reference_pixels(self, content: np.ndarray) -> torch.Tensor:
        if content.ndim == 3:
            content = content[None]
        pixels = torch.from_numpy(np.array(content, copy=True, order="C")).permute(3, 0, 1, 2).unsqueeze(0)
        device = next(self.video_encoder.parameters()).device
        weight_dtype = next(self.video_encoder.parameters()).dtype
        pixels = pixels.to(device=device, dtype=torch.float32).div_(255.0)
        pixel_mean = pixels.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
        pixel_std = pixels.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
        return ((pixels - pixel_mean) / pixel_std).to(weight_dtype)

    def _encode_reference_video(self, content: np.ndarray, *, image: bool) -> torch.Tensor:
        if self.video_encoder is None:
            raise ValueError("MiniMax H3 visual references require --vae during latent caching")
        pixels = self._reference_pixels(content)
        with torch.inference_mode():
            return self.video_encoder.encode_reference(pixels, image=image)[0].to(self.output_dtype)

    def _encode_reference_video_batch(self, contents: list[np.ndarray], *, image: bool) -> list[torch.Tensor]:
        """One VAE forward for several same-shape references/keyframes.

        ``encode_reference`` draws its posterior noise per item from a fixed
        seed, so the stacked call reproduces the per-item latents bit-exactly.
        Callers must only group contents with identical pixel shapes.
        """
        if self.video_encoder is None:
            raise ValueError("MiniMax H3 visual references require --vae during latent caching")

        def attempt(batch: list[np.ndarray]) -> torch.Tensor | None:
            try:
                pixels = torch.cat([self._reference_pixels(content) for content in batch], dim=0)
                with torch.inference_mode():
                    return self.video_encoder.encode_reference(pixels, image=image)
            except torch.OutOfMemoryError:
                return None

        latents = attempt(contents)
        if latents is None:
            if len(contents) == 1:
                raise torch.OutOfMemoryError("H3 visual reference does not fit as a single-item VAE batch")
            midpoint = len(contents) // 2
            return [
                *self._encode_reference_video_batch(contents[:midpoint], image=image),
                *self._encode_reference_video_batch(contents[midpoint:], image=image),
            ]
        if latents.shape[0] != len(contents):
            return [self._encode_reference_video(content, image=image) for content in contents]
        return [latent.to(self.output_dtype) for latent in latents]

    def _encode_reference_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        if self.audio_encoder is None:
            raise ValueError("MiniMax H3 audio references require --audio_vae during latent caching")
        device = next(self.audio_encoder.parameters()).device
        with torch.inference_mode():
            latents = self.audio_encoder.encode(waveform.to(device=device, dtype=torch.float32).unsqueeze(1))
        return latents.to(self.output_dtype)

    def _one_frame_silence(self) -> torch.Tensor:
        if self.audio_encoder is None:
            raise ValueError("MiniMax H3 one-frame latent caching requires --audio_vae for the silence placeholder")
        cached = getattr(self, "_one_frame_silence_latents", None)
        if cached is None:
            waveform = torch.zeros(2, temporal_shape(1).audio_samples, dtype=torch.float32)
            cached = self._encode_reference_audio(waveform).detach().cpu()
            if cached.shape != (2, AUDIO_LATENT_CHANNELS, 2):
                raise ValueError("H3 one-frame silence must encode to two audio latent frames")
            self._one_frame_silence_latents = cached
        return cached

    def _encode_references(
        self,
        item: Any,
        references: list[Any] | None = None,
        pooled_video: dict[int, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        if references is None:
            references = prepare_references(
                item,
                self.reference_image_short_edge,
                self.reference_image_size_mode,
                self.reference_image_max_pixels,
                self.reference_video_short_edge,
                self.reference_video_max_pixels,
                self.reference_video_fps,
            )
        if not references:
            return {}
        video_rows: list[torch.Tensor] = []
        audio_rows: list[torch.Tensor] = []
        video_shapes: list[tuple[int, int, int]] = []
        audio_lengths: list[int] = []
        kinds: list[int] = []
        aligned: list[bool] = []
        source_rates: list[float] = []
        for ref_index, reference in enumerate(references):
            kinds.append(int(reference.kind))
            aligned.append(bool(reference.aligned_to_target))
            source_rates.append(float(reference.source_fps or 0.0))
            latent = None
            if pooled_video is not None and ref_index in pooled_video:
                latent = pooled_video[ref_index]
            elif reference.kind is H3ReferenceKind.IMAGE:
                if reference.image is None:
                    raise ValueError("H3 prepared image reference has no image")
                latent = self._encode_reference_video(np.asarray(reference.image), image=True)
            elif reference.kind is H3ReferenceKind.VIDEO:
                if reference.frames is None:
                    raise ValueError("H3 prepared video reference has no frames")
                frames = reference.frames[: trim_reference_frames(reference.frames.shape[0])]
                latent = self._encode_reference_video(frames, image=False)
            if latent is None:
                video_shapes.append((0, 0, 0))
            else:
                video_shapes.append(tuple(int(value) for value in latent.shape[-3:]))
                video_rows.append(patchify_video_latents(latent[None], VIDEO_DIT_PATCH_SIZE)[0])

            if reference.waveform is None:
                audio_lengths.append(0)
            else:
                audio = self._encode_reference_audio(reference.waveform)
                audio_lengths.append(int(audio.shape[-1]))
                audio_rows.append(pack_audio_latents(audio[None])[0])

        dtype_name = dtype_to_str(self.output_dtype)
        suffix = reference_key_suffix(
            self.reference_image_short_edge,
            self.reference_image_size_mode,
            self.reference_image_max_pixels,
            self.reference_video_short_edge,
            self.reference_video_max_pixels,
            self.reference_video_fps,
        )
        tensors = {
            f"varlen_{H3_REFERENCE_KINDS_KEY}{suffix}_int64": torch.tensor(kinds, dtype=torch.long),
            f"varlen_{H3_REFERENCE_VIDEO_SHAPES_KEY}{suffix}_int64": torch.tensor(video_shapes, dtype=torch.long),
            f"varlen_{H3_REFERENCE_AUDIO_LENGTHS_KEY}{suffix}_int64": torch.tensor(audio_lengths, dtype=torch.long),
            f"varlen_{H3_REFERENCE_VIDEO_ROWS_KEY}{suffix}_{dtype_name}": (
                torch.cat(video_rows)
                if video_rows
                else torch.empty((0, VIDEO_LATENT_CHANNELS * int(np.prod(VIDEO_DIT_PATCH_SIZE))), dtype=self.output_dtype)
            ),
            f"varlen_{H3_REFERENCE_AUDIO_ROWS_KEY}{suffix}_{dtype_name}": (
                torch.cat(audio_rows) if audio_rows else torch.empty((0, AUDIO_LATENT_CHANNELS), dtype=self.output_dtype)
            ),
        }
        if any(aligned):
            tensors[f"varlen_{H3_REFERENCE_ALIGNED_KEY}{suffix}_bool"] = torch.tensor(aligned, dtype=torch.bool)
        if self.reference_video_fps and any(kind == int(H3ReferenceKind.VIDEO) for kind in kinds):
            tensors[f"varlen_{H3_REFERENCE_VIDEO_SOURCE_FPS_KEY}{suffix}_float64"] = torch.tensor(source_rates, dtype=torch.float64)
        if any(reference.kind is H3ReferenceKind.VIDEO for reference in references):
            tensors[H3_REFERENCE_TEMPORAL_CONTRACT_KEY] = torch.tensor(H3_REFERENCE_TEMPORAL_CONTRACT_VERSION, dtype=torch.long)
        return tensors

    def _encode_audio(self, item: Any) -> tuple[torch.Tensor, torch.Tensor]:
        target = self._target_asset(item)
        audio_path = target.metadata.get("audio_path")
        if audio_path:
            frame_count = int(target.metadata.get("audio_frame_count", target.metadata.get("frame_count", 1)))
            target = MediaAsset(
                Path(audio_path),
                MediaModality.AUDIO,
                "target",
                start_seconds=target.start_seconds,
                duration_seconds=target.duration_seconds,
                metadata={"frame_count": frame_count, "fps": target.metadata.get("fps")},
            )
        if target.modality not in {MediaModality.VIDEO, MediaModality.AUDIO}:
            raise ValueError("MiniMax H3 target audio is defined only for video or audio targets")
        if self.audio_encoder is None:
            raise ValueError("MiniMax H3 audio latent caching requires --audio_vae")
        clip = load_audio_asset(target, target_audio_processing_spec(target))
        if clip is None:
            raise RuntimeError("H3 target audio policy unexpectedly dropped the target")
        device = next(self.audio_encoder.parameters()).device
        waveform = clip.waveform.to(device=device, dtype=torch.float32).unsqueeze(1)
        with torch.inference_mode():
            latents = self.audio_encoder.encode(waveform).to(self.output_dtype)
        mask = audio_valid_mask_to_latent_mask(clip.valid_mask)
        if mask.shape != (latents.shape[-1],):
            raise ValueError(f"H3 audio cache length mismatch: encoder produced {latents.shape[-1]} rows, mask has {mask.shape[0]}")
        return latents, mask

    def _resolve_latent_prefetch_workers(self, batch_size: int) -> int:
        raw_env = os.environ.get("MUSUBI_TUNER_H3_LATENT_PREFETCH_WORKERS", "").strip().lower()
        if not raw_env or raw_env in ("0", "off", "false", "none"):
            return 0
        if raw_env == "auto":
            return min(4, batch_size) if batch_size > 0 else 0
        try:
            parsed = int(raw_env)
        except ValueError as exc:
            raise ValueError(f"Invalid MUSUBI_TUNER_H3_LATENT_PREFETCH_WORKERS={raw_env!r}") from exc
        if parsed < 0:
            raise ValueError(f"MUSUBI_TUNER_H3_LATENT_PREFETCH_WORKERS must be non-negative, got {parsed}")
        return min(parsed, batch_size) if batch_size > 0 else 0

    def _prepare_item_references(self, item: Any) -> list[Any]:
        return list(
            prepare_references(
                item,
                self.reference_image_short_edge,
                self.reference_image_size_mode,
                self.reference_image_max_pixels,
                self.reference_video_short_edge,
                self.reference_video_max_pixels,
                self.reference_video_fps,
            )
        )

    def encode_latents(self, batch: list[Any]) -> tuple[dict[str, torch.Tensor], ...]:
        dtype_name = dtype_to_str(self.output_dtype)
        prefetch_workers = self._resolve_latent_prefetch_workers(len(batch))
        # Items in a bucket share resolution and frame count, so their visual
        # targets can run through the VAE as one batch per identical shape.
        # encode/encode_image read only the posterior mean, which makes the
        # stacked call reproduce the per-item latents exactly.
        grouped_latents: dict[int, torch.Tensor] = {}
        groups: dict[tuple[bool, tuple[int, ...]], list[int]] = {}
        for index, item in enumerate(batch):
            if getattr(item, "h3_target_mode", "av") == "audio":
                continue
            content = item.content
            # Target slots are encoded one slice at a time below, so the VAE
            # never sees two slots as neighbouring frames of one clip.
            if not isinstance(content, np.ndarray) or getattr(item, "h3_one_frame_target_indices", None) is not None:
                continue
            normalized = content[None] if content.ndim == 3 else content
            conditioned_image = getattr(item, "h3_image_mode", "none") != "none"
            target = self._target_asset(item)
            is_image = target.modality is MediaModality.IMAGE and not conditioned_image
            groups.setdefault((is_image, tuple(normalized.shape)), []).append(index)

        has_refs = prefetch_workers > 0 and any(reference_assets(item) for item in batch)
        prefetched_refs: dict[int, Future[list[Any]]] = {}
        pool_ctx = ThreadPoolExecutor(max_workers=prefetch_workers) if has_refs else nullcontext()
        with pool_ctx as pool:
            try:
                if pool is not None:
                    for index, item in enumerate(batch):
                        prefetched_refs[index] = pool.submit(self._prepare_item_references, item)
                for (is_image, _), indices in groups.items():
                    if self.video_encoder is None:
                        raise ValueError("MiniMax H3 visual latent caching requires --vae")

                    def attempt(chunk: list[int]) -> dict[int, torch.Tensor] | None:
                        try:
                            pixels = torch.cat([self._video_pixels(batch[index].content) for index in chunk], dim=0)
                            with torch.inference_mode():
                                encode = self.video_encoder.encode_image if is_image else self.video_encoder.encode
                                latents = encode(pixels)
                            return {index: latent.to(self.output_dtype) for index, latent in zip(chunk, latents)}
                        except torch.OutOfMemoryError:
                            if len(chunk) == 1:
                                raise
                            return None

                    def encode_indices(chunk: list[int]) -> None:
                        encoded = attempt(chunk)
                        if encoded is not None:
                            grouped_latents.update(encoded)
                            return
                        # The failed frame, including any partially converted outputs, is gone.
                        gc.collect()
                        clean_memory_on_device(next(self.video_encoder.parameters()).device)
                        midpoint = len(chunk) // 2
                        encode_indices(chunk[:midpoint])
                        encode_indices(chunk[midpoint:])

                    # Bound encoder input and activation size independently of the dataset bucket size.
                    for start in range(0, len(indices), 4):
                        encode_indices(indices[start : start + 4])

                # Reference-side encodes (visual references, keyframes, one-frame
                # controls) batch the same way as targets: encode_reference draws its
                # posterior noise per item from a fixed seed, so stacking same-shape
                # inputs reproduces every solo call's latents exactly.
                prepared_refs: dict[int, list[Any]] = {}
                ref_pending: dict[tuple[bool, tuple[int, ...]], list[tuple[tuple[int, str, int], np.ndarray]]] = {}
                for index, item in enumerate(batch):
                    references = (
                        prefetched_refs[index].result() if index in prefetched_refs else self._prepare_item_references(item)
                    )
                    prepared_refs[index] = references
            except BaseException:
                for future in prefetched_refs.values():
                    future.cancel()
                raise
        for index, item in enumerate(batch):
            references = prepared_refs[index]
            for ref_index, reference in enumerate(references):
                if reference.kind is H3ReferenceKind.IMAGE and reference.image is not None:
                    content = np.asarray(reference.image)
                    ref_pending.setdefault((True, tuple(content.shape)), []).append(((index, "ref", ref_index), content))
                elif reference.kind is H3ReferenceKind.VIDEO and reference.frames is not None:
                    frames = reference.frames[: trim_reference_frames(reference.frames.shape[0])]
                    ref_pending.setdefault((False, tuple(frames.shape)), []).append(((index, "ref", ref_index), frames))
            if getattr(item, "h3_target_mode", "av") == "audio":
                continue
            target = self._target_asset(item)
            conditioned_image = getattr(item, "h3_image_mode", "none") != "none"
            is_image = target.modality is MediaModality.IMAGE and not conditioned_image
            one_frame = bool(getattr(item, "h3_one_frame", False))
            if one_frame and is_image:
                width, height = item.bucket_size
                for cindex, path in enumerate(item.h3_condition_paths):
                    with Image.open(path) as image:
                        content = np.asarray(
                            ImageOps.exif_transpose(image).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                        ).copy()
                    ref_pending.setdefault((True, tuple(content.shape)), []).append(((index, "ctrl", cindex), content))
            if not is_image and not one_frame:
                if conditioned_image:
                    from musubi_tuner.minimax_h3.image_training import condition_images

                    height, width = int(item.content.shape[1]), int(item.content.shape[2])
                    first_content, last_content = tuple(
                        np.asarray(image.resize((width, height), Image.Resampling.LANCZOS)).copy()
                        for image in condition_images(item.h3_image_mode, item.h3_condition_paths)
                    )
                else:
                    first_content, last_content = item.content[0], item.content[-1]
                ref_pending.setdefault((True, tuple(first_content.shape)), []).append(((index, "kf", 0), first_content))
                ref_pending.setdefault((True, tuple(last_content.shape)), []).append(((index, "kf", 1), last_content))
        ref_pool: dict[tuple[int, str, int], torch.Tensor] = {}
        for (image, _), jobs in ref_pending.items():
            for start in range(0, len(jobs), 4):
                chunk = jobs[start : start + 4]
                latents = self._encode_reference_video_batch([content for _, content in chunk], image=image)
                for (key, _), latent in zip(chunk, latents):
                    ref_pool[key] = latent

        results = []
        for index, item in enumerate(batch):
            target = self._target_asset(item)
            target_mode = getattr(item, "h3_target_mode", "av")
            if target_mode == "audio":
                expected = temporal_shape(int(target.metadata["frame_count"]))
                audio, audio_mask = self._encode_audio(item)
                if audio.shape[-1] != expected.audio_latent_frames:
                    raise ValueError(f"H3 audio VAE produced {audio.shape[-1]} rows; expected {expected.audio_latent_frames}")
                latent_height = int(item.original_size[1]) // 16
                latent_width = int(item.original_size[0]) // 16
                tensors = {
                    f"{H3_AUDIO_LATENTS_KEY}_2x32x{audio.shape[-1]}_{dtype_name}": audio,
                    H3_AUDIO_LOSS_MASK_KEY: audio_mask,
                    f"{H3_VIDEO_GEOMETRY_KEY}_int64": torch.tensor([latent_height, latent_width], dtype=torch.long),
                }
                # An audio target has no video rows of its own, but Ref2VA references are
                # cached exactly as they are for a video target: the packed sequence keeps
                # the reference prefix and only the target video block is empty.
                pooled = {
                    slot: latent for (item_index, tag, slot), latent in ref_pool.items() if item_index == index and tag == "ref"
                }
                tensors.update(self._encode_references(item, prepared_refs[index], pooled))
                results.append(tensors)
                continue
            conditioned_image = getattr(item, "h3_image_mode", "none") != "none"
            one_frame = bool(getattr(item, "h3_one_frame", False))
            is_image = target.modality is MediaModality.IMAGE and not conditioned_image
            target_slots = getattr(item, "h3_one_frame_target_indices", None) if one_frame else None
            video = grouped_latents.get(index)
            if target_slots is not None:
                slots = np.asarray(item.content)
                if not is_image or slots.ndim != 4 or slots.shape[0] != len(target_slots):
                    raise ValueError(f"H3 one-frame target slots of {item.item_key!r} must decode to one image per slot")
                # Each slot is its own single-image VAE encode; the slices are only
                # stacked on the latent frame axis afterwards.
                video = torch.cat([self._encode_video(slot, is_image=True) for slot in slots], dim=1)
            elif video is None:
                video = self._encode_video(item.content, is_image=is_image)
            video_frame_count = IMAGE_FRAME_COUNT if is_image else int(item.content.shape[0])
            expected_video_frames = IMAGE_FRAME_COUNT if is_image else temporal_shape(video_frame_count).video_latent_frames
            if target_slots is not None:
                expected_video_frames = len(target_slots)
            if video.shape[1] != expected_video_frames:
                raise ValueError(
                    f"H3 video VAE produced {video.shape[1]} latent frames for {video_frame_count} pixels; "
                    f"expected {expected_video_frames}"
                )
            frame_shape = "x".join(str(value) for value in video.shape[-3:])
            tensors = {f"latents_{frame_shape}_{dtype_name}": video}
            if one_frame:
                if not is_image or video.shape[1] != (1 if target_slots is None else len(target_slots)):
                    raise ValueError("H3 one-frame caching requires a single image target per slot")
                tensors.update(
                    {
                        f"{H3_AUDIO_LATENTS_KEY}_2x32x2_{dtype_name}": self._one_frame_silence(),
                        H3_AUDIO_LOSS_MASK_KEY: torch.zeros(2, dtype=torch.bool),
                    }
                )
                width, height = item.bucket_size
                for cindex, path in enumerate(item.h3_condition_paths):
                    control = ref_pool.get((index, "ctrl", cindex))
                    if control is None:
                        with Image.open(path) as image:
                            content = np.asarray(
                                ImageOps.exif_transpose(image).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                            ).copy()
                        control = self._encode_reference_video(content, image=True)
                    if control.shape != video[:, :1].shape:
                        raise ValueError("H3 one-frame control VAE output must match the target canvas")
                    control_shape = "x".join(str(value) for value in control.shape[-3:])
                    tensors[f"latents_cond_{cindex:03d}_{control_shape}_{dtype_name}"] = control
            if target_slots is not None:
                # One authored mask covers every slot: it is pooled once on the
                # single-frame grid and repeated along the slot axis.
                slot_mask = self._video_loss_mask(item, (1, int(video.shape[-2]), int(video.shape[-1])))
                video_loss_mask = None if slot_mask is None else slot_mask.expand(len(target_slots), -1, -1).contiguous()
            else:
                video_loss_mask = self._video_loss_mask(item, tuple(int(value) for value in video.shape[-3:]))
            if video_loss_mask is not None:
                tensors["video_loss_mask"] = video_loss_mask
            if not one_frame and target_mode != "video" and (not is_image or target.metadata.get("audio_path")):
                audio_frame_count = int(target.metadata.get("audio_frame_count", video_frame_count))
                expected = temporal_shape(audio_frame_count)
                audio, audio_mask = self._encode_audio(item)
                if audio.shape[-1] != expected.audio_latent_frames:
                    raise ValueError(f"H3 audio VAE produced {audio.shape[-1]} rows; expected {expected.audio_latent_frames}")
                tensors.update(
                    {
                        f"{H3_AUDIO_LATENTS_KEY}_2x32x{audio.shape[-1]}_{dtype_name}": audio,
                        H3_AUDIO_LOSS_MASK_KEY: audio_mask,
                    }
                )
            if not is_image:
                first = ref_pool.get((index, "kf", 0))
                last = ref_pool.get((index, "kf", 1))
                if first is None or last is None:
                    if conditioned_image:
                        from musubi_tuner.minimax_h3.image_training import condition_images

                        height, width = int(item.content.shape[1]), int(item.content.shape[2])
                        prepared = tuple(
                            np.asarray(image.resize((width, height), Image.Resampling.LANCZOS)).copy()
                            for image in condition_images(item.h3_image_mode, item.h3_condition_paths)
                        )
                        first_content, last_content = prepared
                    else:
                        first_content, last_content = item.content[0], item.content[-1]
                    if first is None:
                        first = self._encode_reference_video(first_content, image=True)
                    if last is None:
                        last = self._encode_reference_video(last_content, image=True)
                keyframe_rows = torch.cat(
                    (
                        patchify_video_latents(first[None], VIDEO_DIT_PATCH_SIZE)[0],
                        patchify_video_latents(last[None], VIDEO_DIT_PATCH_SIZE)[0],
                    )
                )
                tensors[f"varlen_{H3_KEYFRAME_VIDEO_ROWS_KEY}_{dtype_name}"] = keyframe_rows
            pooled = {slot: latent for (item_index, tag, slot), latent in ref_pool.items() if item_index == index and tag == "ref"}
            tensors.update(self._encode_references(item, prepared_refs[index], pooled))
            results.append(tensors)
        return tuple(results)
