# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import gc
import json
import math
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace as dataclass_replace
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from musubi_tuner.minimax_h3.architecture import (
    AUDIO_FLOW_SHIFT,
    AUDIO_LATENT_CHANNELS,
    AUDIO_SAMPLE_RATE,
    CANVAS_MULTIPLE,
    VIDEO_DIT_PATCH_SIZE,
    VIDEO_FLOW_SHIFT,
    VIDEO_FPS,
    VIDEO_LATENT_CHANNELS,
    VIDEO_SPATIAL_COMPRESSION,
    temporal_shape,
)
from musubi_tuner.minimax_h3.cache import H3_TEXT_HIDDEN_KEY, H3_TEXT_TOKEN_TAGS_KEY
from musubi_tuner.minimax_h3.component_loader import load_audio_vae_encoder, load_video_vae_encoder
from musubi_tuner.minimax_h3.model import MiniMaxH3TokenTag
from musubi_tuner.minimax_h3.one_frame import couple_target_slot_noise, route_keeps_dit_rows
from musubi_tuner.minimax_h3.ref_token_compress import RefVisualCompression, compress_ref2va
from musubi_tuner.minimax_h3.packing import (
    MiniMaxH3GuideGeometry,
    MiniMaxH3ReferenceGeometry,
    build_ref2va_packed_sequence,
    build_row_timesteps,
    build_t2va_packed_sequence,
    pack_audio_latents,
    patchify_video_latents,
    unpack_audio_tokens,
    unpatchify_video_tokens,
)
from musubi_tuner.minimax_h3.references import (
    H3PreparedReference,
    H3ReferenceKind,
    reference_video_rope_stride,
    trim_reference_frames,
)
from musubi_tuner.utils.device_utils import clean_memory_on_device

_SHORT_EDGE = 768


@dataclass(frozen=True)
class H3GeneratedMedia:
    video: torch.Tensor
    audio: torch.Tensor
    fps: int = VIDEO_FPS
    sample_rate: int = AUDIO_SAMPLE_RATE


@dataclass(frozen=True)
class H3EncodedReferences:
    geometries: tuple[MiniMaxH3ReferenceGeometry, ...]
    video_rows: torch.Tensor
    audio_rows: torch.Tensor


@dataclass(frozen=True)
class H3EncodedGuides:
    geometries: tuple[MiniMaxH3GuideGeometry, ...]
    video_rows: torch.Tensor
    audio_rows: torch.Tensor


def _aspect_from_image(path: Path) -> float:
    """Proportions of a reference image, read without decoding its pixels."""
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"reference image has no extent: {path}")
    return width / height


def resolve_canvas_size(ratio: str, reference: Path | None = None) -> tuple[int, int]:
    """Resolve an H3 ratio to its released 768-short-edge canvas.

    The short edge is the quantity the authors hold fixed: their own request to
    a local H3 deployment carries ``"short_edge": 768`` together with
    ``"aspect_ratio": "auto"``, and neither the request schema nor the model
    card states any budget on total pixels.

    Capping the area instead would silently shrink the short edge on wide
    ratios -- under a 768x1344 budget a 21:9 canvas comes out at 1536x672, so
    the widest scenes of a run would be rendered at a lower resolution than
    every other scene in the same run, and nothing in the output says so.

    ``adaptive`` takes the proportions from ``reference`` rather than from a
    fixed list, which is what the authors' own request means by
    ``"aspect_ratio": "auto"``. Rounding to the canvas multiple is the only
    departure from the reference, so the result is the closest canvas the model
    can render; snapping to a named ratio first would throw away that accuracy.
    """
    if ratio == "adaptive":
        if reference is None:
            # Nothing to adapt to: a text-only request carries no image.
            value = 16 / 9
        else:
            value = _aspect_from_image(reference)
    else:
        try:
            aspect_width, aspect_height = (float(item) for item in ratio.split(":"))
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid MiniMax H3 aspect ratio: {ratio!r}") from error
        if aspect_width <= 0 or aspect_height <= 0:
            raise ValueError("MiniMax H3 aspect-ratio values must be positive")
        value = aspect_width / aspect_height
    if not 0.25 <= value <= 4.0:
        raise ValueError("MiniMax H3 supports aspect ratios from 1:4 through 4:1")
    if value >= 1.0:
        width, height = _SHORT_EDGE * value, float(_SHORT_EDGE)
    else:
        width, height = float(_SHORT_EDGE), _SHORT_EDGE / value
    return (
        max(CANVAS_MULTIPLE, round(height / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
        max(CANVAS_MULTIPLE, round(width / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
    )


@dataclass(frozen=True)
class H3NullGuidance:
    """Classifier-free guidance at inference against the BASE's empty-prompt branch.

    A guidance-distilled checkpoint runs one prompted branch and needs no
    guidance; an adapter trained on it with a plain data loss loses part of the
    baked-in amplification (the field settles near 1/w of the base's). This puts
    it back at sampling time: the empty-prompt branch is evaluated with the
    adapters OFF, so it is the frozen checkpoint's own null, and the output is
    ``null + scale * (prompted - null)``. Two forwards per step instead of one.
    ``set_adapter(False)`` / ``set_adapter(True)`` bracket the null forward.
    """

    scale: float
    null_text_hidden: torch.Tensor
    set_adapter: Callable[[bool], None] | None = None
    null_token_tags: torch.Tensor | None = None
    null_token_tags_have_padding: bool | None = None

    def __post_init__(self) -> None:
        if self.null_token_tags is not None and self.null_token_tags_have_padding is None:
            object.__setattr__(self, "null_token_tags_have_padding", bool((self.null_token_tags < 0).any()))


def _guided_transformer_call(transformer, null_guidance: "H3NullGuidance | None", **kwargs):
    """One denoising forward, or two combined under ``null_guidance``."""
    output = transformer(**kwargs)
    if null_guidance is None or null_guidance.scale == 1.0:
        return output
    prompted_hidden = kwargs["encoder_hidden_states"]
    null_hidden = null_guidance.null_text_hidden
    if null_hidden.dim() == prompted_hidden.dim() - 1:
        null_hidden = null_hidden[None]
    null_hidden = null_hidden.to(device=prompted_hidden.device, dtype=prompted_hidden.dtype)
    if tuple(null_hidden.shape) != tuple(prompted_hidden.shape):
        raise ValueError(
            f"MiniMax H3 null guidance needs a layout-preserving null presentation: prompted text is "
            f"{tuple(prompted_hidden.shape)}, null is {tuple(null_hidden.shape)}"
        )
    null_kwargs = {**kwargs, "encoder_hidden_states": null_hidden}
    if null_guidance.null_token_tags is not None and "token_tags" in kwargs and "text_indices" in kwargs:
        null_text_tags = null_guidance.null_token_tags
        if null_text_tags.ndim != 1 or null_text_tags.shape[0] != prompted_hidden.shape[1]:
            raise ValueError(
                f"MiniMax H3 null guidance token tags must match prompted text rows {prompted_hidden.shape[1]}, "
                f"got {tuple(null_text_tags.shape)}"
            )
        base_tags = kwargs["token_tags"].clone()
        text_idx = kwargs["text_indices"].to(device=base_tags.device)
        tags_dev = null_text_tags.to(device=base_tags.device, dtype=base_tags.dtype)
        if base_tags.ndim == 2:
            base_tags[:, text_idx] = tags_dev[None, :]
        else:
            base_tags[text_idx] = tags_dev
        null_kwargs["token_tags"] = base_tags
        null_kwargs["token_tags_have_padding"] = bool(null_guidance.null_token_tags_have_padding)
    if null_guidance.set_adapter is not None:
        null_guidance.set_adapter(False)
    try:
        null = transformer(**null_kwargs)
    finally:
        if null_guidance.set_adapter is not None:
            null_guidance.set_adapter(True)
    scale = float(null_guidance.scale)
    return dataclass_replace(
        output,
        video=None if output.video is None else null.video + scale * (output.video - null.video),
        audio=None if output.audio is None else null.audio + scale * (output.audio - null.audio),
    )


_H3_BASE_SCHEDULES = frozenset(("linear", "beta", "beta57"))
_H3_SAMPLERS = frozenset(("euler", "sde", "res_2s", "res_2m"))


def _beta_base(num_inference_steps: int, alpha: float = 0.6, beta: float = 0.6) -> torch.Tensor:
    """Return descending approximate Beta quantiles without an optional SciPy dependency."""
    resolution = 20001
    thetas = torch.linspace(0.0, 0.5 * math.pi, resolution, dtype=torch.float64)
    integrand = 2.0 * thetas.sin() ** (2.0 * alpha - 1.0) * thetas.cos() ** (2.0 * beta - 1.0)
    integrand[0] = 0.0
    integrand[-1] = 0.0
    widths = thetas[1:] - thetas[:-1]
    cdf = torch.cat([torch.zeros(1, dtype=torch.float64), (0.5 * widths * (integrand[1:] + integrand[:-1])).cumsum(0)])
    cdf = cdf / cdf[-1]
    grid = thetas.sin() ** 2
    quantiles = torch.linspace(1.0, 0.0, num_inference_steps, dtype=torch.float64)
    order = torch.argsort(quantiles)
    index = torch.searchsorted(cdf, quantiles[order].contiguous()).clamp(1, resolution - 1)
    low, high = cdf[index - 1], cdf[index]
    span = (high - low).clamp_min(torch.finfo(torch.float64).tiny)
    weight = ((quantiles[order] - low) / span).clamp(0.0, 1.0)
    values = grid[index - 1] + weight * (grid[index] - grid[index - 1])
    result = torch.empty_like(values)
    result[order] = values
    return result.to(torch.float32)


def _validate_sampler_options(
    *,
    sampler: str,
    base_schedule: str,
    sde_eta: float,
    res_c2: float,
    video_shift: float = VIDEO_FLOW_SHIFT,
    audio_shift: float = AUDIO_FLOW_SHIFT,
) -> None:
    if sampler not in _H3_SAMPLERS:
        raise ValueError(f"unknown MiniMax H3 sampler: {sampler!r}")
    if base_schedule not in _H3_BASE_SCHEDULES:
        raise ValueError(f"unknown MiniMax H3 base schedule: {base_schedule!r}")
    if not math.isfinite(sde_eta) or not 0.0 <= sde_eta <= 1.0:
        raise ValueError(f"MiniMax H3 SDE eta must be finite and lie in [0, 1], got {sde_eta}")
    _validate_res_c2(res_c2)
    if sampler != "sde" and sde_eta != 0.0:
        raise ValueError("MiniMax H3 SDE eta is only used by the sde sampler")
    if sampler != "res_2s" and res_c2 != 0.5:
        raise ValueError("MiniMax H3 res_2s node is only used by the res_2s sampler")
    if not math.isfinite(video_shift) or video_shift <= 0.0:
        raise ValueError(f"MiniMax H3 video flow shift must be finite and positive, got {video_shift}")
    if not math.isfinite(audio_shift) or audio_shift <= 0.0:
        raise ValueError(f"MiniMax H3 audio flow shift must be finite and positive, got {audio_shift}")


def shifted_flow_schedule(
    num_inference_steps: int,
    shift: float,
    device: torch.device,
    base_schedule: str = "linear",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return shifted sigmas and model timesteps, including terminal sigma zero."""
    if num_inference_steps < 2:
        raise ValueError("MiniMax H3 inference requires at least two sigma points")
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("MiniMax H3 flow shift must be finite and positive")
    if base_schedule == "linear":
        base = torch.linspace(1.0, 0.0, num_inference_steps, dtype=torch.float32)
    elif base_schedule == "beta":
        base = _beta_base(num_inference_steps)
    elif base_schedule == "beta57":
        base = _beta_base(num_inference_steps, alpha=0.5, beta=0.7)
    else:
        raise ValueError(f"unknown MiniMax H3 base schedule: {base_schedule!r}")
    sigmas = shift * base / (1.0 + (shift - 1.0) * base)
    sigmas[0] = 1.0
    sigmas[-1] = 0.0
    if not bool(torch.isfinite(sigmas).all()):
        raise ValueError(f"MiniMax H3 flow shift {shift} is not representable on the float32 sigma grid")
    if not bool((sigmas[1:] < sigmas[:-1]).all()):
        raise ValueError(f"MiniMax H3 flow shift {shift} does not produce a strictly descending float32 sigma grid")
    sigmas = torch.unique_consecutive(sigmas).to(device)
    if sigmas.numel() != num_inference_steps:
        raise ValueError(
            f"MiniMax H3 {base_schedule} schedule collapsed to {sigmas.numel()} distinct float32 points from {num_inference_steps}"
        )
    return sigmas, 1.0 - sigmas[:-1]


@contextmanager
def count_model_evaluations(transformer: torch.nn.Module):
    """Count actual forward calls across all denoising passes and guidance branches."""
    counts = {"model_evaluations": 0}

    def record_call(_module, _args):
        counts["model_evaluations"] += 1

    hook = transformer.register_forward_pre_hook(record_call)
    try:
        yield counts
    finally:
        hook.remove()


def start_index_for_strength(sigmas: torch.Tensor, strength: float) -> int:
    """Schedule position a refinement of the given strength starts from.

    ``strength`` is the share of the schedule left to walk, the usual meaning
    for image-to-image work: one repeats the whole schedule, one half runs the
    later half. It is deliberately not read as a noise level, because H3 shifts
    its sigma curve by twelve: sigma sits near one for most of the schedule and
    falls only at the end, so a sigma of one half would leave a single step out
    of nineteen.
    """
    if not 0.0 < strength <= 1.0:
        raise ValueError("denoise strength must lie in (0, 1]")
    steps = int(sigmas.numel()) - 1
    remaining = max(1, int(round(steps * strength)))
    return steps - remaining


def noise_to_sigma(sample: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Place a clean latent back on the flow path at noise level ``sigma``."""
    return (1.0 - sigma) * sample + sigma * noise


def denoised_estimate(sample: torch.Tensor, prediction: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
    """Recover the model's clean-sample estimate from its data-ward velocity."""
    sigma_from_timestep = 1.0 - timestep.to(device=sample.device, dtype=sample.dtype)
    return sample + sigma_from_timestep * prediction.to(sample.dtype)


def _step_from_denoised(sample: torch.Tensor, denoised: torch.Tensor, sigma, sigma_next) -> torch.Tensor:
    """Take one first-order rectified-flow step from a clean-sample estimate."""
    ratio = torch.as_tensor(sigma_next, device=sample.device, dtype=torch.float32) / torch.as_tensor(
        sigma, device=sample.device, dtype=torch.float32
    )
    return (ratio * sample.float() + (1.0 - ratio) * denoised.float()).to(sample.dtype)


def data_ward_euler_step(
    sample: torch.Tensor,
    prediction: torch.Tensor,
    timestep: torch.Tensor,
    sigma: torch.Tensor,
    sigma_next: torch.Tensor,
) -> torch.Tensor:
    """One deterministic H3 rectified-flow step for a data-ward velocity."""
    return _step_from_denoised(sample, denoised_estimate(sample, prediction, timestep), sigma, sigma_next)


def data_ward_sde_step(
    sample: torch.Tensor,
    denoised: torch.Tensor,
    sigma: float,
    sigma_next: float,
    eta: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Replace an ``eta`` share of implied noise while preserving the next marginal."""
    if not math.isfinite(eta) or not 0.0 <= eta <= 1.0:
        raise ValueError(f"MiniMax H3 SDE eta must be finite and lie in [0, 1], got {eta}")
    result = _step_from_denoised(sample, denoised, sigma, sigma_next)
    if eta == 0.0 or sigma_next <= 0.0:
        return result
    fresh = torch.randn(sample.shape, generator=generator, device=sample.device, dtype=torch.float32)
    implied = (result.float() - (1.0 - sigma_next) * denoised.float()) / sigma_next
    mixed = math.sqrt(1.0 - eta**2) * implied + eta * fresh
    return ((1.0 - sigma_next) * denoised.float() + sigma_next * mixed).to(sample.dtype)


def _flow_lambda(sigma: float) -> float:
    """Return the exponential-solver coordinate ``log((1 - sigma) / sigma)``."""
    if sigma >= 1.0:
        return float("-inf")
    if sigma <= 0.0:
        return float("inf")
    return math.log((1.0 - sigma) / sigma)


_LAMBDA_SATURATION = 700.0


def _sigma_from_flow_lambda(value: float) -> float:
    if value >= _LAMBDA_SATURATION:
        return 0.0
    if value <= -_LAMBDA_SATURATION:
        return 1.0
    return 1.0 / (1.0 + math.exp(value))


def _validate_res_c2(c2: float) -> None:
    if not math.isfinite(c2) or not 0.0 < c2 <= 1.0:
        raise ValueError(f"MiniMax H3 res_2s node must be finite and lie in (0, 1], got {c2}")
    if c2 < 0.5 / torch.finfo(torch.float32).max:
        raise ValueError(f"MiniMax H3 res_2s node {c2} produces an unrepresentable stage weight")


def res_2s_stage_sigma(sigma: float, sigma_next: float, c2: float) -> float:
    """Place the RES 2S interior stage at fraction ``c2`` in lambda space."""
    _validate_res_c2(c2)
    if c2 == 1.0:
        return sigma_next
    lambda_current = _flow_lambda(sigma)
    step = _flow_lambda(sigma_next) - lambda_current
    stage_sigma = _sigma_from_flow_lambda(lambda_current + c2 * step)
    if 0.0 < sigma_next < sigma < 1.0:
        sigma32 = torch.tensor(sigma, dtype=torch.float32).item()
        sigma_next32 = torch.tensor(sigma_next, dtype=torch.float32).item()
        stage_sigma32 = torch.tensor(stage_sigma, dtype=torch.float32).item()
        if not sigma_next32 < stage_sigma32 < sigma32:
            raise ValueError(f"MiniMax H3 res_2s node {c2} collapses on the float sigma grid")
    return stage_sigma


def _res_2s_stage_weight(step: float, c2: float) -> float:
    _validate_res_c2(c2)
    if abs(step) < 1e-6:
        weight = 1.0 / (2.0 * c2)
    else:
        phi1 = math.expm1(step) / step
        phi2 = (math.expm1(step) - step) / step**2
        weight = (phi1 - phi2) / (c2 * phi1)
    if not math.isfinite(weight) or abs(weight) > torch.finfo(torch.float32).max:
        raise ValueError(f"MiniMax H3 res_2s node {c2} produces an unrepresentable stage weight")
    return weight


def data_ward_res_2s_step(
    sample: torch.Tensor,
    denoised: torch.Tensor,
    stage_denoised: torch.Tensor | None,
    sigma: float,
    sigma_next: float,
    c2: float = 0.5,
) -> torch.Tensor:
    """Take one second-order single-step update from an interior x0 estimate."""
    _validate_res_c2(c2)
    if stage_denoised is None or sigma_next <= 0.0 or sigma >= 1.0:
        return _step_from_denoised(sample, denoised, sigma, sigma_next)
    step = _flow_lambda(sigma_next) - _flow_lambda(sigma)
    weight = _res_2s_stage_weight(step, c2)
    blended = ((1.0 - weight) * denoised.float() + weight * stage_denoised.float().to(denoised.device)).to(sample.dtype)
    return _step_from_denoised(sample, blended, sigma, sigma_next)


def data_ward_res_2m_step(
    sample: torch.Tensor,
    denoised: torch.Tensor,
    previous_denoised: torch.Tensor | None,
    sigma_previous: float | None,
    sigma: float,
    sigma_next: float,
) -> torch.Tensor:
    """Take one second-order multistep update using the preceding x0 estimate."""
    first_order = previous_denoised is None or sigma_previous is None or sigma_next <= 0.0
    if not first_order:
        h = _flow_lambda(sigma_next) - _flow_lambda(sigma)
        h_previous = _flow_lambda(sigma) - _flow_lambda(sigma_previous)
        ratio = h_previous / h if h != 0.0 else float("inf")
        weight = 0.0 if not math.isfinite(ratio) or ratio == 0.0 else 1.0 / (2.0 * ratio)
        if weight != 0.0:
            denoised = (1.0 + weight) * denoised.float() - weight * previous_denoised.float().to(denoised.device)
            denoised = denoised.to(sample.dtype)
    return _step_from_denoised(sample, denoised, sigma, sigma_next)


def _validate_res_2s_schedule(sigmas: torch.Tensor, c2: float) -> None:
    for index in range(sigmas.numel() - 1):
        sigma = float(sigmas[index])
        sigma_next = float(sigmas[index + 1])
        if sigma >= 1.0 or sigma_next <= 0.0:
            continue
        res_2s_stage_sigma(sigma, sigma_next, c2)
        _res_2s_stage_weight(_flow_lambda(sigma_next) - _flow_lambda(sigma), c2)


def _validate_geometry(height: int, width: int, frame_count: int) -> None:
    if height <= 0 or width <= 0 or height % CANVAS_MULTIPLE or width % CANVAS_MULTIPLE:
        raise ValueError(f"MiniMax H3 height and width must be positive multiples of {CANVAS_MULTIPLE}")
    temporal_shape(frame_count)


def prepare_keyframe_image(image: Image.Image, height: int, width: int, *, stretch: bool) -> Image.Image:
    """Place an FL2VA keyframe on the target canvas using the released resize policy."""
    image = image.convert("RGB")
    if image.size == (width, height):
        return image
    if stretch:
        return image.resize((width, height), Image.Resampling.LANCZOS)
    scale = max(width / image.width, height / image.height)
    resized_width = max(width, round(image.width * scale))
    resized_height = max(height, round(image.height * scale))
    image = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
    left = (resized_width - width) // 2
    top = (resized_height - height) // 2
    return image.crop((left, top, left + width, top + height))


def _condition_noise(rows: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Draw from the sampling stream, then move noise to the encoded rows."""
    return torch.randn(rows.shape, generator=generator, device=generator.device, dtype=torch.float32).to(rows.device)


def _augment_keyframe_rows(
    rows: torch.Tensor, rows_per_anchor: int, seed: int | None = None, *, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Apply independent released fixed-timestep condition noise to each row."""
    augmented = []
    if generator is None:
        if seed is None:
            raise ValueError("MiniMax H3 condition noise requires a seed or sampling generator")
        generator = torch.Generator(device="cpu").manual_seed(seed)
    for anchor_rows in rows.split(rows_per_anchor):
        augmented.append(0.999 * anchor_rows.float() + 0.001 * _condition_noise(anchor_rows, generator))
    return torch.cat(augmented)


@torch.no_grad()
def encode_keyframe_images(
    video_vae: Path,
    images: list[Image.Image],
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Sequentially load the video encoder and return patchified FL2VA rows for each image."""
    if not images:
        return ()
    video_encoder = load_video_vae_encoder(video_vae, device)
    rows = []
    for image in images:
        content = np.array(image, dtype=np.uint8, copy=True, order="C")
        pixels = torch.from_numpy(content).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
        weight_dtype = next(video_encoder.parameters()).dtype
        pixels = pixels.to(device=device, dtype=torch.float32).div_(255.0)
        mean = pixels.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
        std = pixels.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
        latent = video_encoder.encode_reference(((pixels - mean) / std).to(weight_dtype), image=True)[0]
        rows.append(patchify_video_latents(latent[None], VIDEO_DIT_PATCH_SIZE)[0].cpu())
    del video_encoder
    clean_memory_on_device(device)
    return tuple(rows)


def _reference_pixels(content: np.ndarray, device: torch.device) -> torch.Tensor:
    if content.ndim == 3:
        content = content[None]
    pixels = torch.from_numpy(np.array(content, copy=True, order="C")).permute(3, 0, 1, 2).unsqueeze(0)
    return pixels.to(device=device, dtype=torch.float32).div_(255.0)


@torch.no_grad()
def encode_reference_media(
    video_vae: Path,
    audio_vae: Path,
    references: tuple[H3PreparedReference, ...],
    device: torch.device,
    *,
    video_stride_rope: bool = False,
) -> H3EncodedReferences:
    """Sequentially encode Ref2VA visual and audio payloads without co-resident VAEs."""
    if not references:
        raise ValueError("MiniMax H3 Ref2VA encoding requires at least one reference")
    strides = [
        reference_video_rope_stride(ref.sample_fps, ref.source_fps)
        if video_stride_rope and ref.kind is H3ReferenceKind.VIDEO and not ref.aligned_to_target
        else 1.0
        for ref in references
    ]
    video_shapes: list[tuple[int, int, int] | None] = [None] * len(references)
    video_rows_by_reference: list[torch.Tensor | None] = [None] * len(references)
    audio_lengths = [0] * len(references)
    audio_rows_by_reference: list[torch.Tensor | None] = [None] * len(references)

    if any(reference.kind is not H3ReferenceKind.AUDIO for reference in references):
        video_encoder = load_video_vae_encoder(video_vae, device)
        weight_dtype = next(video_encoder.parameters()).dtype
        for index, reference in enumerate(references):
            if reference.kind is H3ReferenceKind.IMAGE:
                if reference.image is None:
                    raise ValueError("H3 prepared image reference has no image")
                content = np.asarray(reference.image)
                image = True
            elif reference.kind is H3ReferenceKind.VIDEO:
                if reference.frames is None:
                    raise ValueError("H3 prepared video reference has no frames")
                content = reference.frames[: trim_reference_frames(reference.frames.shape[0])]
                image = False
            else:
                continue
            pixels = _reference_pixels(content, device)
            mean = pixels.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
            std = pixels.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
            pixels.sub_(mean).div_(std)
            latent = video_encoder.encode_reference(pixels.to(weight_dtype), image=image)[0]
            video_shapes[index] = tuple(int(value) for value in latent.shape[-3:])
            video_rows_by_reference[index] = patchify_video_latents(latent[None], VIDEO_DIT_PATCH_SIZE)[0].float().cpu()
            del pixels, latent
        del video_encoder
        gc.collect()
        clean_memory_on_device(device)

    if any(reference.waveform is not None for reference in references):
        audio_encoder = load_audio_vae_encoder(audio_vae, device)
        for index, reference in enumerate(references):
            if reference.waveform is not None:
                waveform = reference.waveform.to(device=device, dtype=torch.float32).unsqueeze(1)
                latent = audio_encoder.encode(waveform)
                audio_lengths[index] = int(latent.shape[-1])
                audio_rows_by_reference[index] = pack_audio_latents(latent[None])[0].float().cpu()
                del waveform, latent
        del audio_encoder
        gc.collect()
        clean_memory_on_device(device)

    geometries = []
    video_rows = []
    audio_rows = []
    for reference, video_shape, video_rows_item, audio_length, audio_rows_item, stride in zip(
        references,
        video_shapes,
        video_rows_by_reference,
        audio_lengths,
        audio_rows_by_reference,
        strides,
    ):
        if video_shape is None:
            latent_frames = latent_height = latent_width = 0
        else:
            latent_frames, latent_height, latent_width = video_shape
            if video_rows_item is None:
                raise RuntimeError("MiniMax H3 reference video shape has no packed rows")
            video_rows.append(video_rows_item)
        if audio_rows_item is not None:
            audio_rows.append(audio_rows_item)
        geometries.append(
            MiniMaxH3ReferenceGeometry(
                kind=int(reference.kind),
                num_latent_frames=latent_frames,
                latent_height=latent_height,
                latent_width=latent_width,
                num_audio_latents=audio_length,
                aligned_to_target=reference.aligned_to_target,
                video_time_stride=stride,
            )
        )
    return H3EncodedReferences(
        geometries=tuple(geometries),
        video_rows=(
            torch.cat(video_rows)
            if video_rows
            else torch.empty((0, VIDEO_LATENT_CHANNELS * int(np.prod(VIDEO_DIT_PATCH_SIZE))), dtype=torch.float32)
        ),
        audio_rows=torch.cat(audio_rows) if audio_rows else torch.empty((0, AUDIO_LATENT_CHANNELS), dtype=torch.float32),
    )


@torch.no_grad()
def encode_guide_media(
    video_vae: Path,
    audio_vae: Path,
    guides: tuple[tuple[int, H3PreparedReference | None, H3PreparedReference | None], ...],
    target_audio_latents: int,
    device: torch.device,
) -> H3EncodedGuides:
    """Encode prepared visual/audio guides and merge paired streams by origin."""
    geometries = []
    video_rows = []
    audio_rows = []
    for frame_index, video_guide, audio_guide in guides:
        prepared = tuple(value for value in (video_guide, audio_guide) if value is not None)
        encoded = encode_reference_media(video_vae, audio_vae, prepared, device)
        video_geometry = next((value for value in encoded.geometries if value.kind != int(H3ReferenceKind.AUDIO)), None)
        audio_geometry = next((value for value in encoded.geometries if value.num_audio_latents), None)
        num_audio_latents = 0 if audio_geometry is None else audio_geometry.num_audio_latents
        max_audio_latents = max(0, math.floor(target_audio_latents - (5.0 / 3.0) * frame_index))
        num_audio_latents = min(num_audio_latents, max_audio_latents)
        if video_geometry is not None:
            video_rows.append(encoded.video_rows)
        if num_audio_latents:
            audio_latent = unpack_audio_tokens(encoded.audio_rows[None], num_audio_latents=audio_geometry.num_audio_latents)
            audio_rows.append(pack_audio_latents(audio_latent[..., :num_audio_latents])[0])
        geometries.append(
            MiniMaxH3GuideGeometry(
                frame_index,
                num_video_latents=0 if video_geometry is None else video_geometry.num_latent_frames,
                num_audio_latents=num_audio_latents,
            )
        )
    return H3EncodedGuides(
        geometries=tuple(geometries),
        video_rows=(
            torch.cat(video_rows)
            if video_rows
            else torch.empty((0, VIDEO_LATENT_CHANNELS * int(np.prod(VIDEO_DIT_PATCH_SIZE))), dtype=torch.float32)
        ),
        audio_rows=torch.cat(audio_rows) if audio_rows else torch.empty((0, AUDIO_LATENT_CHANNELS), dtype=torch.float32),
    )


def _augment_reference_video_rows(
    rows: torch.Tensor,
    references: tuple[MiniMaxH3ReferenceGeometry, ...],
    patch_size: tuple[int, int, int],
    generator: torch.Generator,
    compression: RefVisualCompression | None = None,
) -> torch.Tensor:
    augmented = []
    cursor = 0
    for reference in references:
        count = reference.num_video_rows(patch_size) if compression is None else compression.video_count(reference, patch_size)
        if not count:
            continue
        reference_rows = rows[cursor : cursor + count]
        cursor += count
        augmented.append(0.999 * reference_rows.float() + 0.001 * _condition_noise(reference_rows, generator))
    if cursor != rows.shape[0]:
        raise ValueError("MiniMax H3 Ref2VA video rows do not match their reference geometry")
    return torch.cat(augmented) if augmented else rows


def _target_video_latent_frames(shape, frame_count: int, target_indices: tuple[int, ...] | None) -> int:
    """Target latent frames: one per one-frame target slot, else the clip's own count."""
    if target_indices is None:
        return shape.video_latent_frames
    if frame_count != 1:
        raise ValueError("MiniMax H3 one-frame target slots require frame_count 1")
    if not target_indices:
        raise ValueError("MiniMax H3 one-frame target slots must not be empty")
    return len(target_indices)


@torch.no_grad()
def denoise_fl2va(
    transformer: torch.nn.Module,
    conditioning: dict[str, torch.Tensor],
    *,
    height: int,
    width: int,
    frame_count: int,
    num_inference_steps: int,
    generator: torch.Generator,
    device: torch.device,
    keyframe_rows: torch.Tensor | None = None,
    keyframe_anchors: tuple[str, ...] = (),
    condition_seed: int = 0,  # Legacy argument; condition noise shares generator.
    show_progress: bool = True,
    init_video: torch.Tensor | None = None,
    init_audio: torch.Tensor | None = None,
    denoise_strength: float = 1.0,
    null_guidance: H3NullGuidance | None = None,
    one_frame_target_index: int | None = None,
    one_frame_control_indices: tuple[int, ...] | None = None,
    one_frame_target_indices: tuple[int, ...] | None = None,
    target_noise_coupling: str = "independent",
    one_frame_placement_indices: tuple[int, ...] = (),
    base_schedule: str = "linear",
    sampler: str = "euler",
    video_shift: float = VIDEO_FLOW_SHIFT,
    audio_shift: float = AUDIO_FLOW_SHIFT,
    sde_eta: float = 0.0,
    res_c2: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate FL2VA joint latents with optional first/last keyframe conditioning.

    Given ``init_video`` and ``init_audio``, the run refines those latents instead
    of starting from noise: they are re-noised to ``denoise_strength`` and only
    the remaining part of the schedule is walked. This is what a second pass at a
    larger canvas needs.

    ``one_frame_target_indices`` generates one single-frame target slot per
    signed index in one joint pass; ``target_noise_coupling`` selects whether the
    slots start from independent or shared noise. ``one_frame_placement_indices``
    are controls a reference route keeps out of the DiT: they emit no rows but
    keep their part in the slot placement.
    """
    _validate_sampler_options(
        sampler=sampler,
        base_schedule=base_schedule,
        sde_eta=sde_eta,
        res_c2=res_c2,
        video_shift=video_shift,
        audio_shift=audio_shift,
    )
    _validate_geometry(height, width, frame_count)
    video_sigmas, video_timesteps = shifted_flow_schedule(num_inference_steps, video_shift, device, base_schedule)
    audio_sigmas, audio_timesteps = shifted_flow_schedule(num_inference_steps, audio_shift, device, base_schedule)
    if video_timesteps.shape != audio_timesteps.shape:
        raise RuntimeError("MiniMax H3 video and audio schedules produced different step counts")
    if sampler == "res_2s":
        _validate_res_2s_schedule(video_sigmas, res_c2)
        _validate_res_2s_schedule(audio_sigmas, res_c2)
    shape = temporal_shape(frame_count)
    config = transformer.config
    latent_height = height // VIDEO_SPATIAL_COMPRESSION
    latent_width = width // VIDEO_SPATIAL_COMPRESSION
    video_latent_frames = _target_video_latent_frames(shape, frame_count, one_frame_target_indices)
    video = torch.randn(
        (1, config.in_channels, video_latent_frames, latent_height, latent_width),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    if one_frame_target_indices is not None:
        video = couple_target_slot_noise(video, target_noise_coupling)
    audio = torch.randn(
        (1, 2, config.audio_in_channels, shape.audio_latent_frames),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    text_hidden = conditioning[H3_TEXT_HIDDEN_KEY]
    text_tags = conditioning[H3_TEXT_TOKEN_TAGS_KEY]
    if text_hidden.ndim != 2 or text_hidden.shape[-1] != config.text_dim:
        raise ValueError(f"MiniMax H3 conditioning must have shape [tokens, {config.text_dim}]")
    if text_tags.shape != (text_hidden.shape[0],) or text_tags.dtype != torch.long:
        raise ValueError("MiniMax H3 conditioning tags must be int64 with one entry per text row")
    rows_per_anchor = (latent_height // config.patch_size[1]) * (latent_width // config.patch_size[2])
    condition_count = len(one_frame_control_indices) if one_frame_control_indices is not None else len(keyframe_anchors)
    expected_keyframe_rows = condition_count * rows_per_anchor
    keyframe_width = config.in_channels * config.patch_size[0] * config.patch_size[1] * config.patch_size[2]
    if expected_keyframe_rows:
        if keyframe_rows is None or keyframe_rows.shape != (expected_keyframe_rows, keyframe_width):
            actual = None if keyframe_rows is None else tuple(keyframe_rows.shape)
            raise ValueError(f"MiniMax H3 keyframe rows have shape {actual}, expected {(expected_keyframe_rows, keyframe_width)}")
        keyframe_rows = _augment_keyframe_rows(keyframe_rows, rows_per_anchor, generator=generator).to(device)
    elif keyframe_rows is not None:
        raise ValueError("MiniMax H3 keyframe rows require condition anchors")
    layout = build_t2va_packed_sequence(
        text_tags,
        num_latent_frames=video_latent_frames,
        latent_height=latent_height,
        latent_width=latent_width,
        num_audio_latents=shape.audio_latent_frames,
        patch_size=tuple(config.patch_size),
        keyframe_anchors=keyframe_anchors if one_frame_control_indices is None else tuple(range(condition_count)),
        one_frame_target_index=one_frame_target_index,
        one_frame_control_indices=one_frame_control_indices,
        one_frame_target_indices=one_frame_target_indices,
        one_frame_placement_indices=one_frame_placement_indices,
    )
    text_hidden = text_hidden[None].to(device)
    token_tags = layout.token_tags.to(device)
    position_ids = layout.position_ids.to(device)
    video_indices = layout.video_indices.to(device)
    audio_indices = layout.audio_indices.to(device)
    text_indices = layout.text_indices.to(device)
    if (init_video is None) != (init_audio is None):
        raise ValueError("MiniMax H3 refinement needs both video and audio latents")
    if init_video is not None:
        start = start_index_for_strength(video_sigmas, denoise_strength)
        if init_video.shape != video.shape or init_audio.shape != audio.shape:
            raise ValueError(
                f"MiniMax H3 refinement latents have shapes {tuple(init_video.shape)}/{tuple(init_audio.shape)}, "
                f"expected {tuple(video.shape)}/{tuple(audio.shape)}"
            )
        video = noise_to_sigma(init_video.to(device=device, dtype=video.dtype), video, video_sigmas[start])
        audio = noise_to_sigma(init_audio.to(device=device, dtype=audio.dtype), audio, audio_sigmas[start])
        video_sigmas, video_timesteps = video_sigmas[start:], video_timesteps[start:]
        audio_sigmas, audio_timesteps = audio_sigmas[start:], audio_timesteps[start:]

    iterator = zip(video_timesteps, audio_timesteps)
    if show_progress:
        iterator = tqdm(iterator, total=video_timesteps.numel(), desc="MiniMax H3 denoising")
    autocast_enabled = device.type == "cuda"
    previous_video_denoised: torch.Tensor | None = None
    previous_audio_denoised: torch.Tensor | None = None

    def x0_estimates(
        video_sample: torch.Tensor,
        audio_sample: torch.Tensor,
        video_timestep: torch.Tensor,
        audio_timestep: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_rows = patchify_video_latents(video_sample, tuple(config.patch_size))
        if keyframe_rows is not None:
            video_rows = torch.cat((keyframe_rows[None], video_rows), dim=1)
        audio_rows = pack_audio_latents(audio_sample)
        condition_timestep = (
            torch.maximum(video_timestep.reshape(1), torch.tensor([0.999], device=device)) if keyframe_rows is not None else None
        )
        timestep, timestep_indices = build_row_timesteps(
            layout,
            video_timestep,
            audio_timestep,
            condition_timestep,
        )
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
            output = _guided_transformer_call(
                transformer,
                null_guidance,
                video_hidden_states=video_rows,
                audio_hidden_states=audio_rows,
                encoder_hidden_states=text_hidden,
                timestep=timestep.to(device),
                timestep_indices=timestep_indices.to(device),
                token_tags=token_tags,
                token_tags_have_padding=bool((layout.token_tags < 0).any()),
                position_ids=position_ids,
                video_indices=video_indices,
                audio_indices=audio_indices,
                text_indices=text_indices,
            )
        video_prediction = unpatchify_video_tokens(
            output.video[:, layout.num_condition_video_rows :],
            latent_shape=(config.in_channels, video_latent_frames, latent_height, latent_width),
            patch_size=tuple(config.patch_size),
        )
        # Strip observed audio the same way Ref2VA does. The FL2VA layout carries
        # no condition audio until extension supplies some, at which point
        # unpacking the whole block would misalign every remaining latent.
        audio_prediction = unpack_audio_tokens(
            output.audio[:, layout.num_condition_audio_rows :],
            num_audio_latents=shape.audio_latent_frames,
        )
        return (
            denoised_estimate(video_sample, video_prediction, video_timestep),
            denoised_estimate(audio_sample, audio_prediction, audio_timestep),
        )

    for index, (video_timestep, audio_timestep) in enumerate(iterator):
        video_denoised, audio_denoised = x0_estimates(video, audio, video_timestep, audio_timestep)
        if sampler == "euler":
            video = _step_from_denoised(video, video_denoised, video_sigmas[index], video_sigmas[index + 1])
            audio = _step_from_denoised(audio, audio_denoised, audio_sigmas[index], audio_sigmas[index + 1])
        elif sampler == "sde":
            video = data_ward_sde_step(
                video,
                video_denoised,
                float(video_sigmas[index]),
                float(video_sigmas[index + 1]),
                sde_eta,
                generator,
            )
            audio = data_ward_sde_step(
                audio,
                audio_denoised,
                float(audio_sigmas[index]),
                float(audio_sigmas[index + 1]),
                sde_eta,
                generator,
            )
        elif sampler == "res_2s":
            video_sigma, video_sigma_next = float(video_sigmas[index]), float(video_sigmas[index + 1])
            audio_sigma, audio_sigma_next = float(audio_sigmas[index]), float(audio_sigmas[index + 1])
            video_stage = audio_stage = None
            degenerate = video_sigma_next <= 0.0 or audio_sigma_next <= 0.0 or video_sigma >= 1.0 or audio_sigma >= 1.0
            if not degenerate:
                video_stage_sigma = res_2s_stage_sigma(video_sigma, video_sigma_next, res_c2)
                audio_stage_sigma = res_2s_stage_sigma(audio_sigma, audio_sigma_next, res_c2)
                video_stage_sample = _step_from_denoised(video, video_denoised, video_sigma, video_stage_sigma)
                audio_stage_sample = _step_from_denoised(audio, audio_denoised, audio_sigma, audio_stage_sigma)
                video_stage, audio_stage = x0_estimates(
                    video_stage_sample,
                    audio_stage_sample,
                    torch.full_like(video_timestep, 1.0 - video_stage_sigma),
                    torch.full_like(audio_timestep, 1.0 - audio_stage_sigma),
                )
            video = data_ward_res_2s_step(video, video_denoised, video_stage, video_sigma, video_sigma_next, res_c2)
            audio = data_ward_res_2s_step(audio, audio_denoised, audio_stage, audio_sigma, audio_sigma_next, res_c2)
        else:
            video = data_ward_res_2m_step(
                video,
                video_denoised,
                previous_video_denoised,
                None if index == 0 else float(video_sigmas[index - 1]),
                float(video_sigmas[index]),
                float(video_sigmas[index + 1]),
            )
            audio = data_ward_res_2m_step(
                audio,
                audio_denoised,
                previous_audio_denoised,
                None if index == 0 else float(audio_sigmas[index - 1]),
                float(audio_sigmas[index]),
                float(audio_sigmas[index + 1]),
            )
            previous_video_denoised, previous_audio_denoised = video_denoised, audio_denoised
    return video, audio


@torch.no_grad()
def denoise_ref2va(
    transformer: torch.nn.Module,
    conditioning: dict[str, torch.Tensor],
    references: H3EncodedReferences,
    *,
    height: int,
    width: int,
    frame_count: int,
    num_inference_steps: int,
    generator: torch.Generator,
    device: torch.device,
    keyframe_rows: torch.Tensor | None = None,
    keyframe_anchors: tuple[str | int, ...] = (),
    guide_geometries: tuple[MiniMaxH3GuideGeometry, ...] = (),
    guide_video_rows: torch.Tensor | None = None,
    guide_audio_rows: torch.Tensor | None = None,
    condition_seed: int = 0,  # Legacy argument; condition noise shares generator.
    show_progress: bool = True,
    init_video: torch.Tensor | None = None,
    init_audio: torch.Tensor | None = None,
    denoise_strength: float = 1.0,
    null_guidance: H3NullGuidance | None = None,
    one_frame_target_index: int | None = None,
    one_frame_target_indices: tuple[int, ...] | None = None,
    target_noise_coupling: str = "independent",
    reference_route: str = "dual",
    reserved_reference_time: float = 0.0,
    ref_compression: RefVisualCompression | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate joint AV latents with ordered Ref2VA image, video, and audio context.

    Given ``init_video`` and ``init_audio``, the run refines those latents instead
    of starting from noise: they are re-noised to ``denoise_strength`` and only
    the remaining part of the schedule is walked. This is what a second pass at a
    larger canvas needs.

    A ``reference_route`` without DiT rows (``qwen_image_only``, ``text_only``)
    runs with an empty reference block; ``reserved_reference_time`` keeps the
    rotary span those references take under ``dual``.
    """
    _validate_geometry(height, width, frame_count)
    if route_keeps_dit_rows(reference_route):
        if not references.geometries and not guide_geometries:
            raise ValueError("MiniMax H3 Ref2VA denoising requires a reference or guide")
    elif references.geometries:
        raise ValueError(f"MiniMax H3 --h3_reference_route {reference_route} carries no DiT reference rows")
    shape = temporal_shape(frame_count)
    config = transformer.config
    patch_size = tuple(config.patch_size)
    latent_height = height // VIDEO_SPATIAL_COMPRESSION
    latent_width = width // VIDEO_SPATIAL_COMPRESSION
    video_latent_frames = _target_video_latent_frames(shape, frame_count, one_frame_target_indices)
    video = torch.randn(
        (1, config.in_channels, video_latent_frames, latent_height, latent_width),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    if one_frame_target_indices is not None:
        video = couple_target_slot_noise(video, target_noise_coupling)
    audio = torch.randn(
        (1, 2, config.audio_in_channels, shape.audio_latent_frames),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    text_hidden = conditioning[H3_TEXT_HIDDEN_KEY]
    text_tags = conditioning[H3_TEXT_TOKEN_TAGS_KEY]
    if text_hidden.ndim != 2 or text_hidden.shape[-1] != config.text_dim:
        raise ValueError(f"MiniMax H3 conditioning must have shape [tokens, {config.text_dim}]")
    if text_tags.shape != (text_hidden.shape[0],) or text_tags.dtype != torch.long:
        raise ValueError("MiniMax H3 conditioning tags must be int64 with one entry per text row")
    layout = build_ref2va_packed_sequence(
        text_tags,
        references.geometries,
        num_latent_frames=video_latent_frames,
        latent_height=latent_height,
        latent_width=latent_width,
        num_audio_latents=shape.audio_latent_frames,
        patch_size=patch_size,
        keyframe_anchors=keyframe_anchors,
        guides=guide_geometries,
        one_frame_target_index=one_frame_target_index,
        one_frame_target_indices=one_frame_target_indices,
        **({"reserved_reference_time": reserved_reference_time} if reserved_reference_time else {}),
    )
    video_width = config.in_channels * patch_size[0] * patch_size[1] * patch_size[2]
    expected_reference_video_rows = sum(geometry.num_video_rows(patch_size) for geometry in references.geometries)
    rows_per_anchor = (latent_height // patch_size[1]) * (latent_width // patch_size[2])
    expected_keyframe_rows = len(keyframe_anchors) * rows_per_anchor
    expected_reference_audio_rows = sum(geometry.num_audio_rows for geometry in references.geometries)
    expected_guide_video_rows = sum(geometry.num_video_rows(rows_per_anchor) for geometry in guide_geometries)
    expected_guide_audio_rows = sum(geometry.num_audio_rows for geometry in guide_geometries)
    if references.video_rows.shape != (expected_reference_video_rows, video_width):
        raise ValueError(
            f"MiniMax H3 reference video rows have shape {tuple(references.video_rows.shape)}, "
            f"expected {(expected_reference_video_rows, video_width)}"
        )
    if references.audio_rows.shape != (expected_reference_audio_rows, config.audio_in_channels):
        raise ValueError(
            f"MiniMax H3 reference audio rows have shape {tuple(references.audio_rows.shape)}, "
            f"expected {(expected_reference_audio_rows, config.audio_in_channels)}"
        )
    if expected_keyframe_rows:
        if keyframe_rows is None or keyframe_rows.shape != (expected_keyframe_rows, video_width):
            actual = None if keyframe_rows is None else tuple(keyframe_rows.shape)
            raise ValueError(f"MiniMax H3 keyframe rows have shape {actual}, expected {(expected_keyframe_rows, video_width)}")
        keyframe_rows = _augment_keyframe_rows(keyframe_rows, rows_per_anchor, generator=generator).to(device)
    elif keyframe_rows is not None:
        raise ValueError("MiniMax H3 keyframe rows require keyframe anchors")
    if expected_guide_video_rows:
        if guide_video_rows is None or guide_video_rows.shape != (expected_guide_video_rows, video_width):
            actual = None if guide_video_rows is None else tuple(guide_video_rows.shape)
            raise ValueError(
                f"MiniMax H3 guide video rows have shape {actual}, expected {(expected_guide_video_rows, video_width)}"
            )
        chunks = []
        cursor = 0
        for geometry in guide_geometries:
            rows = geometry.num_video_rows(rows_per_anchor)
            if rows:
                chunks.append(_augment_keyframe_rows(guide_video_rows[cursor : cursor + rows], rows, generator=generator))
                cursor += rows
        guide_video_rows = torch.cat(chunks).to(device)
    elif guide_video_rows is not None:
        raise ValueError("MiniMax H3 guide video rows require visual guide geometry")
    if expected_guide_audio_rows:
        if guide_audio_rows is None or guide_audio_rows.shape != (expected_guide_audio_rows, config.audio_in_channels):
            actual = None if guide_audio_rows is None else tuple(guide_audio_rows.shape)
            raise ValueError(
                f"MiniMax H3 guide audio rows have shape {actual}, expected {(expected_guide_audio_rows, config.audio_in_channels)}"
            )
        guide_audio_rows = guide_audio_rows.to(device)
    elif guide_audio_rows is not None:
        raise ValueError("MiniMax H3 guide audio rows require audio guide geometry")
    reference_video = references.video_rows
    if ref_compression is not None:
        paired = ref_compression.qwen < 1 and null_guidance is not None and null_guidance.scale != 1
        if paired:
            null_tags = null_guidance.null_token_tags
            visual = int(MiniMaxH3TokenTag.VIDEO)
            if null_tags is not None and not torch.equal(null_tags.cpu() == visual, text_tags.cpu() == visual):
                raise ValueError("Ref2VA null guidance requires matching Qwen visual spans for compression")
            null_hidden = null_guidance.null_text_hidden
            if null_hidden.ndim == text_hidden.ndim + 1 and null_hidden.shape[0] == 1:
                null_hidden = null_hidden.squeeze(0)
            if null_hidden.shape != text_hidden.shape:
                raise ValueError(
                    f"Ref2VA null hidden shape {tuple(null_hidden.shape)} must match text hidden shape {tuple(text_hidden.shape)}"
                )
            text_hidden = torch.stack((text_hidden, null_hidden.to(text_hidden)))
        layout, text_hidden, reference_video, text_ids = compress_ref2va(
            layout, text_hidden, reference_video, references.geometries, patch_size, ref_compression
        )
        if paired:
            text_hidden, null_hidden = text_hidden.unbind()
            if null_tags is not None and text_ids is not None:
                null_tags = null_tags[text_ids.to(null_tags.device)]
            null_guidance = dataclass_replace(null_guidance, null_text_hidden=null_hidden, null_token_tags=null_tags)
    reference_video = _augment_reference_video_rows(
        reference_video,
        references.geometries,
        patch_size,
        generator,
        ref_compression,
    ).to(device)
    reference_audio = references.audio_rows.to(device)
    text_hidden = text_hidden[None].to(device)
    token_tags = layout.token_tags.to(device)
    position_ids = layout.position_ids.to(device)
    video_indices = layout.video_indices.to(device)
    audio_indices = layout.audio_indices.to(device)
    text_indices = layout.text_indices.to(device)
    video_sigmas, video_timesteps = shifted_flow_schedule(num_inference_steps, VIDEO_FLOW_SHIFT, device)
    audio_sigmas, audio_timesteps = shifted_flow_schedule(num_inference_steps, AUDIO_FLOW_SHIFT, device)
    if video_timesteps.shape != audio_timesteps.shape:
        raise RuntimeError("MiniMax H3 video and audio schedules produced different step counts")

    if (init_video is None) != (init_audio is None):
        raise ValueError("MiniMax H3 refinement needs both video and audio latents")
    if init_video is not None:
        start = start_index_for_strength(video_sigmas, denoise_strength)
        if init_video.shape != video.shape or init_audio.shape != audio.shape:
            raise ValueError(
                f"MiniMax H3 refinement latents have shapes {tuple(init_video.shape)}/{tuple(init_audio.shape)}, "
                f"expected {tuple(video.shape)}/{tuple(audio.shape)}"
            )
        video = noise_to_sigma(init_video.to(device=device, dtype=video.dtype), video, video_sigmas[start])
        audio = noise_to_sigma(init_audio.to(device=device, dtype=audio.dtype), audio, audio_sigmas[start])
        video_sigmas, video_timesteps = video_sigmas[start:], video_timesteps[start:]
        audio_sigmas, audio_timesteps = audio_sigmas[start:], audio_timesteps[start:]

    iterator = zip(video_timesteps, audio_timesteps)
    if show_progress:
        iterator = tqdm(iterator, total=video_timesteps.numel(), desc="MiniMax H3 denoising")
    autocast_enabled = device.type == "cuda"
    for index, (video_timestep, audio_timestep) in enumerate(iterator):
        target_video_rows = patchify_video_latents(video, patch_size)
        target_audio_rows = pack_audio_latents(audio)
        video_parts = [reference_video[None]]
        if keyframe_rows is not None:
            video_parts.append(keyframe_rows[None])
        if guide_video_rows is not None:
            video_parts.append(guide_video_rows[None])
        video_parts.append(target_video_rows)
        video_rows = torch.cat(video_parts, dim=1)
        audio_parts = [reference_audio[None]]
        if guide_audio_rows is not None:
            audio_parts.append(guide_audio_rows[None])
        audio_parts.append(target_audio_rows)
        audio_rows = torch.cat(audio_parts, dim=1)
        condition_video_timestep = torch.maximum(
            video_timestep.reshape(1),
            torch.tensor([0.999], device=device),
        )
        timestep, timestep_indices = build_row_timesteps(
            layout,
            video_timestep,
            audio_timestep,
            condition_video_timestep,
            torch.ones(1, device=device),
        )
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
            output = _guided_transformer_call(
                transformer,
                null_guidance,
                video_hidden_states=video_rows,
                audio_hidden_states=audio_rows,
                encoder_hidden_states=text_hidden,
                timestep=timestep.to(device),
                timestep_indices=timestep_indices.to(device),
                token_tags=token_tags,
                token_tags_have_padding=bool((layout.token_tags < 0).any()),
                position_ids=position_ids,
                video_indices=video_indices,
                audio_indices=audio_indices,
                text_indices=text_indices,
            )
        video_prediction = unpatchify_video_tokens(
            output.video[:, layout.num_condition_video_rows :],
            latent_shape=(config.in_channels, video_latent_frames, latent_height, latent_width),
            patch_size=patch_size,
        )
        audio_prediction = unpack_audio_tokens(
            output.audio[:, layout.num_condition_audio_rows :],
            num_audio_latents=shape.audio_latent_frames,
        )
        video = data_ward_euler_step(
            video,
            video_prediction,
            video_timestep,
            video_sigmas[index],
            video_sigmas[index + 1],
        )
        audio = data_ward_euler_step(
            audio,
            audio_prediction,
            audio_timestep,
            audio_sigmas[index],
            audio_sigmas[index + 1],
        )
    return video, audio


@torch.no_grad()
def decode_latents_sequentially(
    video_decoder: torch.nn.Module,
    audio_decoder: torch.nn.Module,
    video_latents: torch.Tensor,
    audio_latents: torch.Tensor,
    device: torch.device,
) -> H3GeneratedMedia:
    """Decode video and audio one module at a time to minimize peak residency."""
    try:
        video_decoder.to(device).eval()
        video = video_decoder.decode(video_latents.to(device)).cpu()
    finally:
        video_decoder.to("cpu")
        clean_memory_on_device(device)
    try:
        audio_decoder.to(device).eval()
        audio = audio_decoder.decode(audio_latents.to(device)).cpu()
    finally:
        audio_decoder.to("cpu")
        clean_memory_on_device(device)
    planned_audio_samples = round(video.shape[2] * AUDIO_SAMPLE_RATE / VIDEO_FPS)
    common_audio_samples = min(audio.shape[-1], planned_audio_samples)
    common_video_frames = min(video.shape[2], max(1, round(common_audio_samples * VIDEO_FPS / AUDIO_SAMPLE_RATE)))
    video = video[:, :, :common_video_frames]
    audio = audio[:, :, :common_audio_samples]
    return H3GeneratedMedia(video=video, audio=audio)


def save_av_mp4(media: H3GeneratedMedia, output: Path, metadata: dict | None = None) -> None:
    """Mux an RGB video tensor and synchronized stereo waveform into an MP4 file."""
    if media.video.ndim != 5 or media.video.shape[:2] != (1, 3):
        raise ValueError(f"video must have shape [1, 3, F, H, W], got {tuple(media.video.shape)}")
    if media.audio.ndim != 3 or media.audio.shape[:2] != (1, 2):
        raise ValueError(f"audio must have shape [1, 2, samples], got {tuple(media.audio.shape)}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = (media.video[0].permute(1, 2, 3, 0).clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    audio = media.audio[0].clamp(-1, 1).numpy().astype(np.float32, copy=False)
    with av.open(str(output), mode="w") as container:
        video_stream = container.add_stream("libx264", rate=media.fps)
        video_stream.width = frames.shape[2]
        video_stream.height = frames.shape[1]
        video_stream.pix_fmt = "yuv420p"
        audio_stream = container.add_stream("aac", rate=media.sample_rate)
        audio_stream.layout = "stereo"
        for frame_array in frames:
            frame = av.VideoFrame.from_ndarray(frame_array, format="rgb24")
            for packet in video_stream.encode(frame):
                container.mux(packet)
        for packet in video_stream.encode():
            container.mux(packet)

        samples_per_frame = 1024
        pts = 0
        for start in range(0, audio.shape[1], samples_per_frame):
            chunk = np.ascontiguousarray(audio[:, start : start + samples_per_frame])
            frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
            frame.sample_rate = media.sample_rate
            frame.time_base = Fraction(1, media.sample_rate)
            frame.pts = pts
            pts += chunk.shape[1]
            for packet in audio_stream.encode(frame):
                container.mux(packet)
        for packet in audio_stream.encode():
            container.mux(packet)
    if metadata is not None:
        output.with_suffix(output.suffix + ".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
