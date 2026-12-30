from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import torch

from musubi_tuner.minimax_h3.architecture import AUDIO_FLOW_SHIFT, VIDEO_FLOW_SHIFT
from musubi_tuner.minimax_h3.references import (
    REFERENCE_IMAGE_SHORT_EDGE,
    REFERENCE_IMAGE_SIZE_MODE,
    REFERENCE_VIDEO_FPS,
    REFERENCE_VIDEO_MAX_PIXELS,
    REFERENCE_VIDEO_SHORT_EDGE,
    validate_reference_image_short_edge,
    validate_reference_image_sizing,
    validate_reference_video_fps,
    validate_reference_video_sizing,
)
from musubi_tuner.minimax_h3.request import H3GenerationRequest
from musubi_tuner.minimax_h3.training import H3FusedArm, H3ModelPrediction, H3TrainingMode


class H3LatentEncoder(Protocol):
    def encode_latents(self, batch: list[Any]) -> Any:
        """Encode image or joint AV caches; image caches contain no audio tensors."""
        ...


class H3ConditioningEncoder(Protocol):
    conditioning_requires_content: bool

    def encode_conditioning(
        self,
        batch: list[Any],
        *,
        include_empty: bool = False,
        include_qwen_control_dropout: bool = False,
    ) -> Any: ...


class H3Generator(Protocol):
    def generate(self, request: H3GenerationRequest) -> None: ...


class H3TrainingBackend(Protocol):
    supports_paired_conditioning: bool

    def get_training_transformer(self) -> torch.nn.Module: ...

    def predict_training(
        self,
        transformer: torch.nn.Module,
        batch: dict[str, Any],
        video_hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        video_timestep: torch.Tensor,
        audio_timestep: torch.Tensor,
        *,
        conditioning: Literal["prompt", "empty"] | tuple[Literal["prompt", "empty"], ...] = "prompt",
        reference_modality: Literal["av", "video", "audio"] = "av",
        # Extension context. Only forwarded when non-zero, so a backend that
        # does not support it may omit these parameters entirely.
        extension_video_frames: int = 0,
        extension_audio_latents: int = 0,
    ) -> H3ModelPrediction: ...

    def predict_training_fused(self, transformer: torch.nn.Module, arms: Sequence[H3FusedArm]) -> list[H3ModelPrediction]:
        """Several training forwards through ONE pass over the transformer blocks.

        Optional. Only ``--h3_rollout_fused_teacher`` asks for it, and a backend
        that does not implement it makes that flag fail with a message naming it
        rather than quietly falling back to the two-forward path.
        """
        ...


class H3BackendUnavailableError(RuntimeError):
    pass


class H3PairedConditioningUnsupportedError(RuntimeError):
    """Raised before execution when two H3 conditioning layouts cannot share a forward."""

    pass


_SUPPORTED_DTYPES = {"bfloat16", "float16", "float32"}
_SUPPORTED_ATTENTION_MODES = {"torch", "flash", "flash3", "flash4"}


def _validate_dtype(dtype: str) -> None:
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"unsupported H3 compute dtype: {dtype}")


def _reference_short_edge_kwargs(reference_image_short_edge: int) -> dict[str, int]:
    """Route the reference short edge only when it differs from the released one."""
    if reference_image_short_edge == REFERENCE_IMAGE_SHORT_EDGE:
        return {}
    return {"reference_image_short_edge": reference_image_short_edge}


def _reference_sizing_kwargs(mode: str, max_pixels: int) -> dict[str, Any]:
    validate_reference_image_sizing(mode, max_pixels)
    if mode == REFERENCE_IMAGE_SIZE_MODE and max_pixels == 0:
        return {}
    return {"reference_image_size_mode": mode, "reference_image_max_pixels": max_pixels}


def _reference_video_sizing_kwargs(short_edge: int, max_pixels: int) -> dict[str, int]:
    validate_reference_video_sizing(short_edge, max_pixels)
    if short_edge == REFERENCE_VIDEO_SHORT_EDGE and max_pixels == REFERENCE_VIDEO_MAX_PIXELS:
        return {}
    return {"reference_video_short_edge": short_edge, "reference_video_max_pixels": max_pixels}


def _reference_video_fps_kwargs(sample_fps: float) -> dict[str, float]:
    """Route the opt-in reference subsampling rate only when it is enabled."""
    validate_reference_video_fps(sample_fps)
    if sample_fps == REFERENCE_VIDEO_FPS:
        return {}
    return {"reference_video_fps": float(sample_fps)}


def create_latent_encoder(
    *,
    video_vae: Path,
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
) -> H3LatentEncoder:
    """Load the video VAE and, for video datasets, the audio VAE used by latent caching."""
    _validate_dtype(dtype)
    if cache_dtype is not None:
        _validate_dtype(cache_dtype)
    validate_reference_image_short_edge(reference_image_short_edge)
    from musubi_tuner.minimax_h3.integration import create_latent_encoder as create_integrated_latent_encoder

    pooling_kwargs = {} if loss_mask_pooling == "max" else {"loss_mask_pooling": loss_mask_pooling}
    cache_kwargs = {} if cache_dtype is None else {"cache_dtype": cache_dtype}
    if video_vae_chunk_cache_dir is not None:
        cache_kwargs["video_vae_chunk_cache_dir"] = video_vae_chunk_cache_dir
    return create_integrated_latent_encoder(
        video_vae=video_vae,
        audio_vae=audio_vae,
        device=device,
        dtype=dtype,
        **cache_kwargs,
        **_reference_short_edge_kwargs(reference_image_short_edge),
        **_reference_sizing_kwargs(reference_image_size_mode, reference_image_max_pixels),
        **_reference_video_sizing_kwargs(reference_video_short_edge, reference_video_max_pixels),
        **_reference_video_fps_kwargs(reference_video_fps),
        **pooling_kwargs,
    )


def create_conditioning_encoder(
    *,
    text_encoder: Path,
    tokenizer: Path,
    task: str,
    device: str | None,
    dtype: str,
    quantization: Literal["none", "int8", "nf4", "nvfp4", "nvfp4_awq"] = "none",
    blocks_to_stream: int = 0,
    nvfp4_scaled_mm: bool = False,
    reference_image_short_edge: int = REFERENCE_IMAGE_SHORT_EDGE,
    max_caption_tokens: int = 0,
    reference_image_size_mode: str = REFERENCE_IMAGE_SIZE_MODE,
    reference_image_max_pixels: int = 0,
    reference_video_short_edge: int = REFERENCE_VIDEO_SHORT_EDGE,
    reference_video_max_pixels: int = REFERENCE_VIDEO_MAX_PIXELS,
    reference_video_fps: float = REFERENCE_VIDEO_FPS,
    text_visual_max_pixels: int = 0,
    text_visual_max_tokens: int = 0,
    keyframe_visuals: tuple[int, ...] = (),
    reference_route: str = "dual",
) -> H3ConditioningEncoder:
    """Load only the understanding encoder required for conditioning caches."""
    _validate_dtype(dtype)
    validate_reference_image_short_edge(reference_image_short_edge)
    from musubi_tuner.minimax_h3.integration import create_conditioning_encoder as create_integrated_conditioning_encoder

    return create_integrated_conditioning_encoder(
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        task=task,
        device=device,
        dtype=dtype,
        quantization=quantization,
        **({} if blocks_to_stream == 0 else {"blocks_to_stream": blocks_to_stream}),
        **({} if not nvfp4_scaled_mm else {"nvfp4_scaled_mm": True}),
        **({} if text_visual_max_pixels == 0 else {"text_visual_max_pixels": text_visual_max_pixels}),
        **({} if text_visual_max_tokens == 0 else {"text_visual_max_tokens": text_visual_max_tokens}),
        **_reference_short_edge_kwargs(reference_image_short_edge),
        **({} if max_caption_tokens == 0 else {"max_caption_tokens": max_caption_tokens}),
        **_reference_sizing_kwargs(reference_image_size_mode, reference_image_max_pixels),
        **_reference_video_sizing_kwargs(reference_video_short_edge, reference_video_max_pixels),
        **_reference_video_fps_kwargs(reference_video_fps),
        **({} if not keyframe_visuals else {"keyframe_visuals": tuple(keyframe_visuals)}),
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
    ref_compression=None,
) -> H3Generator:
    """Load only the inference variant and components required by the request."""
    _validate_dtype(dtype)
    validate_reference_image_short_edge(reference_image_short_edge)
    from musubi_tuner.minimax_h3.integration import create_generator as create_integrated_generator

    return create_integrated_generator(
        **({"ref_compression": ref_compression} if ref_compression is not None else {}),
        model=model,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        video_vae=video_vae,
        audio_vae=audio_vae,
        device=device,
        dtype=dtype,
        request=request,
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
        adaln_rank=adaln_rank,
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
        **({} if text_visual_max_pixels == 0 else {"text_visual_max_pixels": text_visual_max_pixels}),
        **({} if text_visual_max_tokens == 0 else {"text_visual_max_tokens": text_visual_max_tokens}),
        **_reference_short_edge_kwargs(reference_image_short_edge),
        **_reference_sizing_kwargs(reference_image_size_mode, reference_image_max_pixels),
        **_reference_video_sizing_kwargs(reference_video_short_edge, reference_video_max_pixels),
    )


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
    max_caption_tokens: int = 0,
    reference_image_size_mode: str = REFERENCE_IMAGE_SIZE_MODE,
    reference_image_max_pixels: int = 0,
    reference_video_short_edge: int = REFERENCE_VIDEO_SHORT_EDGE,
    reference_video_max_pixels: int = REFERENCE_VIDEO_MAX_PIXELS,
    reference_video_fps: float = REFERENCE_VIDEO_FPS,
    text_visual_max_pixels: int = 0,
    text_visual_max_tokens: int = 0,
    reference_video_stride_rope: bool = False,
) -> H3TrainingBackend:
    """Load only the transformer required for cache-backed LoRA training.

    The native implementation is adapted through the Musubi-owned
    ``integration`` module. Checkpoints never select Python code.
    """
    _validate_dtype(dtype)
    if attention_mode not in _SUPPORTED_ATTENTION_MODES:
        raise ValueError("MiniMax H3 supports only --sdpa, --flash_attn, --flash3, or --flash4")
    if split_attention:
        raise ValueError("MiniMax H3 does not support split attention")
    validate_reference_image_short_edge(reference_image_short_edge)
    from musubi_tuner.minimax_h3.integration import create_training_backend as create_integrated_training_backend

    return create_integrated_training_backend(
        model=model,
        device=device,
        dtype=dtype,
        mode=mode,
        attention_mode=attention_mode,
        split_attention=split_attention,
        fp8_scaled=fp8_scaled,
        fp8_scaled_mm=fp8_scaled_mm,
        quantization_device=quantization_device,
        int8_convrot=int8_convrot,
        adaln_rank=adaln_rank,
        # Forwarded only when they differ from the released defaults, so the
        # wrapper still routes exactly what it was given.
        **({} if fp8_quantization_mode == "block" else {"fp8_quantization_mode": fp8_quantization_mode}),
        **(
            {}
            if not (convrot_int8 or int8_convrot)
            else {
                **({"convrot_int8": True} if convrot_int8 else {}),
                "convrot_int8_bwd": convrot_int8_bwd,
                "convrot_int8_fwd": convrot_int8_fwd,
            }
        ),
        **({} if target_device is None else {"target_device": target_device}),
        **({"frozen_nvfp4": True} if frozen_nvfp4 else {}),
        **({"frozen_nvfp4_file": frozen_nvfp4_file} if frozen_nvfp4_file else {}),
        **({"frozen_nvfp4_compute": frozen_nvfp4_compute} if frozen_nvfp4_compute != "bf16" else {}),
        **({"frozen_nvfp4_pack_mode": frozen_nvfp4_pack_mode} if frozen_nvfp4_pack_mode != "rtn" else {}),
        **({} if blocks_to_swap == 0 else {"blocks_to_swap": blocks_to_swap}),
        **({} if not block_swap_h2d_only else {"block_swap_h2d_only": True}),
        **({} if low_ram_load else {"low_ram_load": False}),
        **(
            {}
            if not base_lora_weights
            else {"base_lora_weights": base_lora_weights, "base_lora_multipliers": base_lora_multipliers}
        ),
        **_reference_short_edge_kwargs(reference_image_short_edge),
        **({} if max_caption_tokens == 0 else {"max_caption_tokens": max_caption_tokens}),
        **_reference_sizing_kwargs(reference_image_size_mode, reference_image_max_pixels),
        **_reference_video_sizing_kwargs(reference_video_short_edge, reference_video_max_pixels),
        **_reference_video_fps_kwargs(reference_video_fps),
        **({"reference_video_stride_rope": True} if reference_video_stride_rope else {}),
        **({} if text_visual_max_pixels == 0 else {"text_visual_max_pixels": text_visual_max_pixels}),
        **({} if text_visual_max_tokens == 0 else {"text_visual_max_tokens": text_visual_max_tokens}),
    )
