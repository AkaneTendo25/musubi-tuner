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
"""MiniMax H3 T2VA and Ref2VA packed-sequence geometry.

The layout follows the released Diffusers H3 port at revision
``abc5e9bf71fd38f53cd471bc3acaa84bc5ecbfdc``. Musubi keeps the
batch dimension on latent rows so the transforms are directly invertible at
the training boundary; H3 training itself remains batch-size one.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace

import numpy as np
import torch

from musubi_tuner.minimax_h3.model import MiniMaxH3TokenTag
from musubi_tuner.minimax_h3.one_frame import one_frame_origin_shift, validate_target_slot_indices

_AUDIO_CHANNELS = 2
# Public alias: callers outside this module slice packed audio by channel and
# need the stereo count to do it.
AUDIO_CHANNELS = _AUDIO_CHANNELS
_ROPE_FRAME_RESCALE = 5.0 / 3.0
_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_ROPE_SPATIAL_SCALE = 32.0


@dataclass(frozen=True)
class MiniMaxH3PackedSequence:
    sequence_length: int
    position_ids: torch.Tensor
    token_tags: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    num_condition_video_rows: int = 0
    num_condition_audio_rows: int = 0

    def on_device(self, device: torch.device) -> "MiniMaxH3PackedSequence":
        """Transfer all static tensors together, leaving the CPU layout intact."""
        if self.token_tags.device == device:
            return self
        return replace(
            self,
            token_tags=self.token_tags.to(device),
            position_ids=self.position_ids.to(device),
            video_indices=self.video_indices.to(device),
            audio_indices=self.audio_indices.to(device),
            text_indices=self.text_indices.to(device),
        )


@dataclass(frozen=True)
class MiniMaxH3ReferenceGeometry:
    kind: int
    num_latent_frames: int = 0
    latent_height: int = 0
    latent_width: int = 0
    num_audio_latents: int = 0
    aligned_to_target: bool = False
    video_time_stride: float = 1.0

    def num_video_rows(self, patch_size: tuple[int, int, int]) -> int:
        if self.kind == 2:
            return 0
        _, patch_h, patch_w = patch_size
        return self.num_latent_frames * (self.latent_height // patch_h) * (self.latent_width // patch_w)

    @property
    def num_audio_rows(self) -> int:
        return _AUDIO_CHANNELS * self.num_audio_latents


@dataclass(frozen=True)
class MiniMaxH3GuideGeometry:
    """One target-timeline guide block using a decoded pixel-frame origin."""

    frame_index: int
    num_video_latents: int = 0
    num_audio_latents: int = 0

    def num_video_rows(self, rows_per_frame: int) -> int:
        return self.num_video_latents * rows_per_frame

    @property
    def num_audio_rows(self) -> int:
        return _AUDIO_CHANNELS * self.num_audio_latents


def permute_packed_sequence(layout: MiniMaxH3PackedSequence, permutation: torch.Tensor) -> MiniMaxH3PackedSequence:
    """Reorder packed rows while preserving each modality tensor's logical order."""
    if permutation.dtype != torch.long or permutation.shape != (layout.sequence_length,):
        raise ValueError("H3 packed permutation must be one int64 index per sequence row")
    expected = torch.arange(layout.sequence_length, device=permutation.device)
    if not torch.equal(torch.sort(permutation).values, expected):
        raise ValueError("H3 packed permutation must contain every sequence row exactly once")
    inverse = torch.argsort(permutation)
    return MiniMaxH3PackedSequence(
        sequence_length=layout.sequence_length,
        position_ids=layout.position_ids.index_select(0, permutation),
        token_tags=layout.token_tags.index_select(0, permutation),
        video_indices=inverse.index_select(0, layout.video_indices),
        audio_indices=inverse.index_select(0, layout.audio_indices),
        text_indices=inverse.index_select(0, layout.text_indices),
        num_condition_video_rows=layout.num_condition_video_rows,
        num_condition_audio_rows=layout.num_condition_audio_rows,
    )


def patchify_video_latents(latents: torch.Tensor, patch_size: tuple[int, int, int]) -> torch.Tensor:
    """Convert ``[B, C, T, H, W]`` latents to frame-major H3 video rows."""
    if latents.ndim != 5:
        raise ValueError(f"H3 video latents must have shape [B, C, T, H, W], got {tuple(latents.shape)}")
    patch_t, patch_h, patch_w = patch_size
    batch_size, channels, frames, height, width = latents.shape
    if frames % patch_t or height % patch_h or width % patch_w:
        raise ValueError(f"H3 video latents {tuple(latents.shape)} are not divisible by patch {patch_size}")
    latents = latents.reshape(
        batch_size,
        channels,
        frames // patch_t,
        patch_t,
        height // patch_h,
        patch_h,
        width // patch_w,
        patch_w,
    )
    latents = latents.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return latents.reshape(batch_size, -1, channels * patch_t * patch_h * patch_w).contiguous()


def unpatchify_video_tokens(
    rows: torch.Tensor,
    *,
    latent_shape: tuple[int, int, int, int],
    patch_size: tuple[int, int, int],
) -> torch.Tensor:
    """Invert :func:`patchify_video_latents` to ``[B, C, T, H, W]``."""
    if rows.ndim != 3:
        raise ValueError(f"H3 video rows must have shape [B, rows, width], got {tuple(rows.shape)}")
    channels, frames, height, width = latent_shape
    patch_t, patch_h, patch_w = patch_size
    expected_rows = (frames // patch_t) * (height // patch_h) * (width // patch_w)
    expected_width = channels * patch_t * patch_h * patch_w
    if rows.shape[1:] != (expected_rows, expected_width):
        raise ValueError(f"H3 video rows have shape {tuple(rows.shape[1:])}, expected {(expected_rows, expected_width)}")
    rows = rows.reshape(
        rows.shape[0],
        frames // patch_t,
        height // patch_h,
        width // patch_w,
        channels,
        patch_t,
        patch_h,
        patch_w,
    )
    rows = rows.permute(0, 4, 1, 5, 2, 6, 3, 7)
    return rows.reshape(rows.shape[0], channels, frames, height, width).contiguous()


def pack_audio_latents(latents: torch.Tensor) -> torch.Tensor:
    """Convert stereo-major ``[B, 2, 32, T]`` latents to channel-major rows."""
    if latents.ndim != 4 or latents.shape[1] != _AUDIO_CHANNELS:
        raise ValueError(f"H3 audio latents must have shape [B, 2, C, T], got {tuple(latents.shape)}")
    return latents.permute(0, 1, 3, 2).reshape(latents.shape[0], -1, latents.shape[2]).contiguous()


def unpack_audio_tokens(rows: torch.Tensor, *, num_audio_latents: int) -> torch.Tensor:
    """Invert :func:`pack_audio_latents` to stereo-major audio latents."""
    if rows.ndim != 3 or rows.shape[1] != _AUDIO_CHANNELS * num_audio_latents:
        raise ValueError(f"H3 audio rows must have shape [B, {_AUDIO_CHANNELS * num_audio_latents}, C], got {tuple(rows.shape)}")
    rows = rows.reshape(rows.shape[0], _AUDIO_CHANNELS, num_audio_latents, rows.shape[-1])
    return rows.permute(0, 1, 3, 2).contiguous()


@functools.lru_cache(maxsize=128)
def _spatial_position_grid(dim: int, patch: int, sqrt_area: float, density_scale: float = 1.0) -> torch.Tensor:
    ratio = dim / (sqrt_area * density_scale)
    left = (1.0 - ratio) / 2.0
    grid = np.linspace(left, left + ratio, dim // patch, endpoint=False) * _ROPE_SPATIAL_SCALE
    return torch.from_numpy(grid).to(torch.float64)


def _validated_density_scale(spatial_density_scale: float) -> float:
    scale = float(spatial_density_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"H3 spatial density scale must be finite and positive, got {spatial_density_scale}")
    return scale


@functools.lru_cache(maxsize=512)
def _temporal_position_grid(num_latent_frames: int, origin: float) -> torch.Tensor:
    # An audio-only Ref2VA target has no video rows at all. The concatenated
    # leading zero below would otherwise make a zero-frame grid one row long and
    # feed that row into an empty target slice.
    if num_latent_frames <= 0:
        return torch.zeros(0, dtype=torch.float64)
    spans = torch.tensor(
        [_ROPE_FRAME_RESCALE * _ROPE_FRAMES_PER_LATENT[index % len(_ROPE_FRAMES_PER_LATENT)] for index in range(num_latent_frames)],
        dtype=torch.float64,
    )
    return origin + torch.cat((torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)))


@functools.lru_cache(maxsize=512)
def _temporal_position_span(num_latent_frames: int) -> float:
    return sum(
        _ROPE_FRAME_RESCALE * _ROPE_FRAMES_PER_LATENT[index % len(_ROPE_FRAMES_PER_LATENT)] for index in range(num_latent_frames)
    )


@functools.lru_cache(maxsize=128)
def _frame_position_grid(
    latent_height: int,
    latent_width: int,
    patch_h: int,
    patch_w: int,
    spatial_density_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build one frame's spatial RoPE coordinates, area-normalized as released.

    ``spatial_density_scale`` multiplies the area normalization, so token spacing
    is ``patch * _ROPE_SPATIAL_SCALE / (sqrt_area * scale)``. A scale above 1.0
    therefore packs the frame *more densely* -- smaller spacing, the coordinates
    a higher-resolution frame of the same content would receive -- and a scale
    below 1.0 spreads it out. ``1.0`` reproduces the released grid exactly.
    """
    sqrt_area = float(np.sqrt(latent_height * latent_width))
    height_grid = _spatial_position_grid(latent_height, patch_h, sqrt_area, spatial_density_scale)
    width_grid = _spatial_position_grid(latent_width, patch_w, sqrt_area, spatial_density_scale)
    frame_grid = torch.stack(
        [grid.reshape(-1) for grid in torch.meshgrid(height_grid, width_grid, indexing="ij")],
        dim=-1,
    )
    return frame_grid, width_grid


def _fill_audio_positions(
    position_ids: torch.Tensor,
    rows: slice,
    num_audio_latents: int,
    rotary_time: float,
    width_grid: torch.Tensor,
) -> None:
    time = rotary_time + torch.arange(num_audio_latents, dtype=torch.float64)
    position_ids[rows, 0] = time.repeat(_AUDIO_CHANNELS)
    position_ids[rows, 2] = torch.cat(
        (
            torch.full((num_audio_latents,), float(width_grid[0]), dtype=torch.float64),
            torch.full((num_audio_latents,), float(width_grid[-1]), dtype=torch.float64),
        )
    )


def _reference_time_span(reference: MiniMaxH3ReferenceGeometry) -> float:
    if reference.aligned_to_target:
        return 0.0
    if reference.kind == 0:
        return 1.0
    if reference.kind == 2:
        return float(reference.num_audio_latents)
    return max(
        float(reference.num_audio_latents), _temporal_position_span(reference.num_latent_frames) * reference.video_time_stride
    )


def reference_time_span(references: tuple[MiniMaxH3ReferenceGeometry, ...]) -> float:
    """Rotary time the unaligned references of a Ref2VA sequence occupy before the target."""
    return sum((_reference_time_span(reference) for reference in references), 0.0)


def _one_frame_slot_placement(
    target_indices: tuple[int, ...],
    control_indices: tuple[int, ...] | None,
    num_latent_frames: int,
    placement_indices: tuple[int, ...] = (),
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Validate one-frame target slots and return them with the index shift.

    Slot ``k`` is latent frame ``k`` of the target block. Indices are signed
    24 fps pixel frames; the shift from :func:`one_frame_origin_shift` moves the
    earliest target or control onto the media origin, so a negative index never
    reaches the rotary coordinates of the text rows. ``placement_indices`` are
    controls that emit no rows (a reference route keeps them out of the DiT) but
    still take part in the shift, so a route never moves the retained rows.
    """
    if isinstance(target_indices, (str, bytes)) or not isinstance(target_indices, (tuple, list)):
        raise TypeError("H3 one-frame target slot indices must be a sequence of integers")
    if control_indices and placement_indices:
        raise ValueError("H3 one-frame controls are either emitted or placement-only, not both")
    targets, controls = validate_target_slot_indices(
        target_indices, control_indices or tuple(placement_indices), label="H3 one-frame"
    )
    if num_latent_frames != len(targets):
        raise ValueError(
            f"H3 one-frame target slots require one latent frame per slot: {len(targets)} slots, {num_latent_frames} frames"
        )
    shift = one_frame_origin_shift(targets, controls)
    return targets, (() if placement_indices else controls), shift


def _one_frame_slot_times(origin: float, target_indices: tuple[int, ...], index_shift: int) -> torch.Tensor:
    """Rotary time of each target slot: ``origin + 5/3 * (index + shift)``."""
    return torch.tensor(
        [origin + _ROPE_FRAME_RESCALE * (int(index) + index_shift) for index in target_indices],
        dtype=torch.float64,
    )


def build_t2va_packed_sequence(
    text_token_tags: torch.Tensor,
    *,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    patch_size: tuple[int, int, int],
    keyframe_anchors: tuple[str | int, ...] = (),
    num_condition_audio_latents: int = 0,
    spatial_density_scale: float = 1.0,
    one_frame_target_index: int | None = None,
    one_frame_control_indices: tuple[int, ...] | None = None,
    pad_text_rows_to: int | None = None,
    one_frame_target_indices: tuple[int, ...] | None = None,
    one_frame_placement_indices: tuple[int, ...] = (),
) -> MiniMaxH3PackedSequence:
    """Build FL2VA's ``[text | keyframes | condition audio | target audio | target video]`` layout.

    ``keyframe_anchors`` names the temporal position of each conditioning frame.
    ``"first"`` and ``"last"`` are the released FL2VA anchors; ``"last"`` is the
    final *pixel* frame, which is one latent window beyond the final latent
    window's start, so it is deliberately not the same anchor as the integer
    ``num_latent_frames - 1``. An integer anchor names a latent window by index
    and lands on that window's start, exactly where the matching target row sits.

    ``num_condition_audio_latents`` prepends clean duplicates of the target's
    opening audio latents. The duplicates share the opening target coordinates,
    just as keyframe rows share the coordinates of the target frames they show.

    ``spatial_density_scale`` rescales the area normalization of every spatial
    grid in the sequence, keyframe rows included, so a scale above 1.0 packs the
    frames more densely; see :func:`_frame_position_grid`.

    ``one_frame_target_indices`` places one target slot per latent frame at its
    own signed pixel-frame index; ``one_frame_placement_indices`` are controls
    that take part in that placement without emitting rows. See
    :func:`_one_frame_slot_placement`.
    """
    if text_token_tags.ndim != 1 or text_token_tags.numel() == 0:
        raise ValueError("H3 text token tags must be a non-empty one-dimensional tensor")
    if bool(((text_token_tags < -1) | (text_token_tags > int(MiniMaxH3TokenTag.AUDIO))).any()):
        raise ValueError("H3 text token tags must be valid video, text, audio, or padding (-1) modality tags")
    if not bool((text_token_tags >= 0).any()):
        raise ValueError("H3 text token tags must include at least one non-padding token")
    if pad_text_rows_to is not None and (
        isinstance(pad_text_rows_to, bool) or not isinstance(pad_text_rows_to, int) or pad_text_rows_to < 0
    ):
        raise ValueError("H3 text row padding target must be a non-negative integer")
    patch_t, patch_h, patch_w = patch_size
    if patch_t != 1:
        raise ValueError(f"the released H3 transformer requires temporal patch size 1, got {patch_t}")
    if latent_height % patch_h or latent_width % patch_w:
        raise ValueError("H3 latent height and width must be divisible by the spatial patch")
    if num_latent_frames < 0 or num_audio_latents < 0:
        raise ValueError("H3 target latent lengths cannot be negative")
    if num_latent_frames == 0 and num_audio_latents == 0:
        raise ValueError("H3 packed sequences require at least one target modality")
    if keyframe_anchors and num_latent_frames == 0:
        raise ValueError("H3 keyframe conditioning requires a video target")
    if num_condition_audio_latents < 0:
        raise ValueError("H3 audio conditioning length cannot be negative")
    if num_condition_audio_latents and num_audio_latents == 0:
        raise ValueError("H3 audio conditioning requires an audio target")
    density_scale = _validated_density_scale(spatial_density_scale)

    rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)
    # A batched micro-batch pads every item's text block to one common length so
    # the packed indices and the media temporal anchor (which follows
    # num_text_rows) are shared across items; the pad rows carry tag -1, are
    # hidden by the transformer's padding mask, and never reach a loss.
    true_text_rows = int(text_token_tags.shape[0])
    num_text_rows = true_text_rows if pad_text_rows_to is None else max(true_text_rows, int(pad_text_rows_to))
    # "first" and an explicit index 0 name the same coordinate, so they collide;
    # "last" names the final pixel frame and never collides with an index.
    slot_indices = None
    index_shift = 0
    if one_frame_target_indices is not None:
        if one_frame_target_index is not None:
            raise ValueError("H3 one-frame placement takes a target index or target slot indices, not both")
        if keyframe_anchors and one_frame_control_indices is None:
            raise ValueError("H3 one-frame controls require one control index per condition")
        slot_indices, one_frame_control_indices, index_shift = _one_frame_slot_placement(
            one_frame_target_indices, one_frame_control_indices, num_latent_frames, tuple(one_frame_placement_indices)
        )
    elif one_frame_target_index is not None:
        if num_latent_frames != 1:
            raise ValueError("H3 one-frame time placement requires exactly one target latent frame")
        if isinstance(one_frame_target_index, bool) or not isinstance(one_frame_target_index, int) or one_frame_target_index < 0:
            raise ValueError("H3 one-frame target index must be a non-negative integer")
        if one_frame_control_indices is None:
            if keyframe_anchors:
                raise ValueError("H3 one-frame controls require one control index per condition")
            one_frame_control_indices = ()
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in one_frame_control_indices):
            raise ValueError("H3 one-frame control indices must be non-negative integers")
    elif one_frame_control_indices is not None:
        raise ValueError("H3 one-frame control indices require a target index")

    one_frame = one_frame_target_index is not None or slot_indices is not None
    anchor_identities: list[object] = []
    anchors_to_resolve = one_frame_control_indices if one_frame else keyframe_anchors
    for anchor in anchors_to_resolve:
        if one_frame:
            anchor_identities.append(anchor)
            continue
        if isinstance(anchor, bool) or not isinstance(anchor, (str, int)):
            raise ValueError("H3 keyframe anchors must be 'first', 'last', or a latent frame index")
        if anchor == "first":
            anchor_identities.append(0)
        elif anchor == "last":
            anchor_identities.append("last")
        elif isinstance(anchor, int):
            resolved_anchor = anchor if anchor >= 0 else num_latent_frames + anchor
            if not 0 <= resolved_anchor < num_latent_frames:
                raise ValueError(f"H3 keyframe anchor {anchor} is outside the {num_latent_frames} target latent frames")
            anchor_identities.append(int(resolved_anchor))
        else:
            raise ValueError("H3 keyframe anchors must be 'first', 'last', or a latent frame index")
    if not one_frame and len(set(anchor_identities)) != len(anchor_identities):
        raise ValueError("H3 keyframe anchors must be unique")

    condition_count = len(one_frame_control_indices) if one_frame_control_indices is not None else len(keyframe_anchors)
    num_condition_video_rows = condition_count * rows_per_frame
    num_condition_audio_rows = _AUDIO_CHANNELS * num_condition_audio_latents
    num_audio_rows = num_condition_audio_rows + _AUDIO_CHANNELS * num_audio_latents
    num_video_rows = num_latent_frames * rows_per_frame
    condition_start = num_text_rows
    audio_start = condition_start + num_condition_video_rows
    target_audio_start = audio_start + num_condition_audio_rows
    video_start = audio_start + num_audio_rows
    sequence_length = video_start + num_video_rows

    text_indices = torch.arange(num_text_rows)
    audio_indices = torch.arange(audio_start, video_start)
    video_indices = torch.cat((torch.arange(condition_start, audio_start), torch.arange(video_start, sequence_length)))
    token_tags = torch.empty(sequence_length, dtype=torch.long)
    token_tags[:true_text_rows] = text_token_tags.to(device="cpu", dtype=torch.long)
    token_tags[true_text_rows:num_text_rows] = -1
    token_tags[audio_indices] = int(MiniMaxH3TokenTag.AUDIO)
    token_tags[video_indices] = int(MiniMaxH3TokenTag.VIDEO)

    position_ids = torch.zeros(sequence_length, 3, dtype=torch.float64)
    position_ids[text_indices, 0] = torch.arange(num_text_rows, dtype=torch.float64)
    frame_grid, width_grid = _frame_position_grid(latent_height, latent_width, patch_h, patch_w, density_scale)

    latent_starts = _temporal_position_grid(num_latent_frames, float(num_text_rows)) if num_latent_frames else None
    for index, identity in enumerate(anchor_identities):
        if one_frame:
            anchor_time = float(num_text_rows) + _ROPE_FRAME_RESCALE * (int(identity) + index_shift)
        elif identity == "last":
            anchor_time = float(num_text_rows) + _temporal_position_span(num_latent_frames) - _ROPE_FRAME_RESCALE
        else:
            anchor_time = float(latent_starts[identity])
        rows = slice(condition_start + index * rows_per_frame, condition_start + (index + 1) * rows_per_frame)
        position_ids[rows, 0] = anchor_time
        position_ids[rows, 1:] = frame_grid

    target_origin = float(num_text_rows)
    if one_frame_target_index is not None:
        target_origin += _ROPE_FRAME_RESCALE * one_frame_target_index
    slot_times = None
    if slot_indices is not None:
        slot_times = _one_frame_slot_times(float(num_text_rows), slot_indices, index_shift)
        # The audio placeholder starts at slot 0, as it starts at the single
        # target of an unslotted one-frame sequence.
        target_origin = float(slot_times[0])

    # Condition audio duplicates the target's opening span and therefore shares
    # its coordinates. Shifting the complete target by the context length would
    # move audio relative to the unchanged video timeline.
    _fill_audio_positions(
        position_ids,
        slice(audio_start, target_audio_start),
        num_condition_audio_latents,
        target_origin,
        width_grid,
    )
    _fill_audio_positions(
        position_ids,
        slice(target_audio_start, video_start),
        num_audio_latents,
        target_origin,
        width_grid,
    )

    video_positions = torch.empty(num_latent_frames, rows_per_frame, 3, dtype=torch.float64)
    target_times = slot_times if slot_times is not None else _temporal_position_grid(num_latent_frames, target_origin)
    video_positions[:, :, 0] = target_times[:, None]
    video_positions[:, :, 1:] = frame_grid[None]
    position_ids[video_start:] = video_positions.reshape(-1, 3)
    return MiniMaxH3PackedSequence(
        sequence_length=sequence_length,
        position_ids=position_ids,
        token_tags=token_tags,
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
        num_condition_video_rows=num_condition_video_rows,
        num_condition_audio_rows=num_condition_audio_rows,
    )


def build_ref2va_packed_sequence(
    text_token_tags: torch.Tensor,
    references: tuple[MiniMaxH3ReferenceGeometry, ...],
    *,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    patch_size: tuple[int, int, int],
    keyframe_anchors: tuple[str | int, ...] = (),
    guides: tuple[MiniMaxH3GuideGeometry, ...] = (),
    spatial_density_scale: float = 1.0,
    one_frame_target_index: int | None = None,
    pad_text_rows_to: int | None = None,
    one_frame_target_indices: tuple[int, ...] | None = None,
    reserved_reference_time: float = 0.0,
) -> MiniMaxH3PackedSequence:
    """Build ``[text | references | guides | target audio | target video]``.

    ``spatial_density_scale`` rescales the area normalization of every spatial
    grid in the sequence. References and target share the one factor, so their
    coordinates stay in correspondence; see :func:`_frame_position_grid`.

    ``one_frame_target_indices`` places one target slot per latent frame at its
    own signed pixel-frame index, measured from the end of the reference block.

    ``reserved_reference_time`` is the rotary span of references a reference
    route keeps out of the DiT: no rows are emitted for them, but the target
    starts where it would start with them, so a route never moves the target.
    """
    if text_token_tags.ndim != 1 or text_token_tags.numel() == 0:
        raise ValueError("H3 Ref2VA text token tags must be a non-empty vector")
    if bool(((text_token_tags < -1) | (text_token_tags > int(MiniMaxH3TokenTag.AUDIO))).any()):
        raise ValueError("H3 Ref2VA text token tags must be valid video, text, audio, or padding (-1) modality tags")
    if not bool((text_token_tags >= 0).any()):
        raise ValueError("H3 Ref2VA text token tags must include at least one non-padding token")
    if pad_text_rows_to is not None and (
        isinstance(pad_text_rows_to, bool) or not isinstance(pad_text_rows_to, int) or pad_text_rows_to < 0
    ):
        raise ValueError("H3 text row padding target must be a non-negative integer")
    patch_t, patch_h, patch_w = patch_size
    if patch_t != 1:
        raise ValueError(f"the released H3 transformer requires temporal patch size 1, got {patch_t}")
    for reference in references:
        if reference.kind not in (0, 1, 2):
            raise ValueError(f"invalid H3 reference kind: {reference.kind}")
        if reference.kind != 2 and (
            reference.num_latent_frames < 1 or reference.latent_height % patch_h or reference.latent_width % patch_w
        ):
            raise ValueError(f"invalid H3 visual reference geometry: {reference}")
        if reference.num_audio_latents < 0:
            raise ValueError(f"invalid H3 audio reference geometry: {reference}")
        if not math.isfinite(reference.video_time_stride) or reference.video_time_stride <= 0:
            raise ValueError("H3 reference video time stride must be finite and positive")
        if reference.video_time_stride != 1.0 and (reference.kind != 1 or reference.aligned_to_target):
            raise ValueError("H3 reference video time stride applies only to unaligned video references")
        if reference.aligned_to_target:
            if reference.kind != 1:
                raise ValueError("only H3 video references can be aligned to the target timeline")
            if num_latent_frames <= 0:
                raise ValueError("aligned H3 video references require a video target")
            if reference.num_audio_latents:
                raise ValueError("aligned H3 video references must be visual-only")
            expected = (num_latent_frames, latent_height, latent_width)
            observed = (reference.num_latent_frames, reference.latent_height, reference.latent_width)
            if observed != expected:
                raise ValueError(f"aligned H3 video reference geometry {observed} must match target geometry {expected}")
    density_scale = _validated_density_scale(spatial_density_scale)
    slot_indices = None
    index_shift = 0
    if one_frame_target_indices is not None:
        if one_frame_target_index is not None:
            raise ValueError("H3 one-frame placement takes a target index or target slot indices, not both")
        if keyframe_anchors or guides or any(reference.aligned_to_target for reference in references):
            raise ValueError("H3 one-frame target slots cannot be combined with keyframes, guides, or aligned references")
        slot_indices, _, index_shift = _one_frame_slot_placement(one_frame_target_indices, None, num_latent_frames)
    elif one_frame_target_index is not None:
        if num_latent_frames != 1:
            raise ValueError("H3 one-frame time placement requires exactly one target latent frame")
        if isinstance(one_frame_target_index, bool) or not isinstance(one_frame_target_index, int) or one_frame_target_index < 0:
            raise ValueError("H3 one-frame target index must be a non-negative integer")
    if (keyframe_anchors or guides) and num_latent_frames == 0:
        raise ValueError("H3 keyframe conditioning requires a video target")

    anchor_identities: list[object] = []
    for anchor in keyframe_anchors:
        if isinstance(anchor, bool) or not isinstance(anchor, (str, int)):
            raise ValueError("H3 keyframe anchors must be 'first', 'last', or a latent frame index")
        if anchor == "first":
            anchor_identities.append(0)
        elif anchor == "last":
            anchor_identities.append("last")
        elif isinstance(anchor, int):
            resolved_anchor = anchor if anchor >= 0 else num_latent_frames + anchor
            if not 0 <= resolved_anchor < num_latent_frames:
                raise ValueError(f"H3 keyframe anchor {anchor} is outside the {num_latent_frames} target latent frames")
            anchor_identities.append(int(resolved_anchor))
        else:
            raise ValueError("H3 keyframe anchors must be 'first', 'last', or a latent frame index")
    if len(set(anchor_identities)) != len(anchor_identities):
        raise ValueError("H3 keyframe anchors must be unique")

    target_pixel_frames = sum(_ROPE_FRAMES_PER_LATENT[index % 5] for index in range(num_latent_frames))
    legacy_guides: list[MiniMaxH3GuideGeometry] = []
    for identity in anchor_identities:
        if identity == "last":
            pixel_index = target_pixel_frames - 1
        else:
            latent_index = int(identity)
            pixel_index = sum(_ROPE_FRAMES_PER_LATENT[index % 5] for index in range(latent_index))
        legacy_guides.append(MiniMaxH3GuideGeometry(pixel_index, num_video_latents=1))
    all_guides = tuple(legacy_guides) + tuple(guides)
    guide_starts: set[int] = set()
    for guide in all_guides:
        if isinstance(guide.frame_index, bool) or not isinstance(guide.frame_index, int):
            raise ValueError("H3 guide frame indices must be integers")
        if guide.num_video_latents < 0 or guide.num_audio_latents < 0:
            raise ValueError("H3 guide stream lengths must be non-negative")
        if not guide.num_video_latents and not guide.num_audio_latents:
            raise ValueError("H3 guides require video or audio conditioning")
        if not 0 <= guide.frame_index < target_pixel_frames:
            raise ValueError(f"H3 guide frame {guide.frame_index} is outside the {target_pixel_frames} target frames")
        guide_video_frames = sum(_ROPE_FRAMES_PER_LATENT[index % 5] for index in range(guide.num_video_latents))
        if guide.num_video_latents and guide.frame_index + guide_video_frames > target_pixel_frames:
            raise ValueError(
                f"H3 {guide_video_frames}-frame guide at frame {guide.frame_index} does not fit "
                f"inside the {target_pixel_frames}-frame target"
            )
        max_audio_latents = math.floor(num_audio_latents - _ROPE_FRAME_RESCALE * guide.frame_index)
        if guide.num_audio_latents and guide.num_audio_latents > max_audio_latents:
            raise ValueError(
                f"H3 guide audio length {guide.num_audio_latents} at frame {guide.frame_index} exceeds "
                f"the remaining {max(0, max_audio_latents)} target audio latents"
            )
        if guide.frame_index in guide_starts:
            raise ValueError("H3 guide frame indices must be unique")
        guide_starts.add(guide.frame_index)

    # See build_t2va_packed_sequence: pad rows carry tag -1, are masked from
    # attention, and shift the media anchor to the common padded length.
    true_text_rows = int(text_token_tags.numel())
    num_text_rows = true_text_rows if pad_text_rows_to is None else max(true_text_rows, int(pad_text_rows_to))
    num_reference_video_rows = sum(reference.num_video_rows(patch_size) for reference in references)
    num_reference_audio_rows = sum(reference.num_audio_rows for reference in references)
    rows_per_target_frame = (latent_height // patch_h) * (latent_width // patch_w)
    num_guide_video_rows = sum(guide.num_video_rows(rows_per_target_frame) for guide in all_guides)
    num_guide_audio_rows = sum(guide.num_audio_rows for guide in all_guides)
    target_video_rows = num_latent_frames * (latent_height // patch_h) * (latent_width // patch_w)
    target_audio_rows = _AUDIO_CHANNELS * num_audio_latents
    sequence_length = (
        num_text_rows
        + num_reference_video_rows
        + num_reference_audio_rows
        + num_guide_video_rows
        + num_guide_audio_rows
        + target_audio_rows
        + target_video_rows
    )
    position_ids = torch.zeros(sequence_length, 3, dtype=torch.float64)
    position_ids[:num_text_rows, 0] = torch.arange(num_text_rows, dtype=torch.float64)
    target_frame_grid, target_width_grid = _frame_position_grid(latent_height, latent_width, patch_h, patch_w, density_scale)

    video_indices: list[torch.Tensor] = []
    audio_indices: list[torch.Tensor] = []
    cursor = num_text_rows
    rotary_time = float(num_text_rows)
    for reference in references:
        rotary_time += _reference_time_span(reference)
    if not math.isfinite(reserved_reference_time) or reserved_reference_time < 0:
        raise ValueError("H3 reserved reference time must be non-negative")
    target_time = rotary_time + float(reserved_reference_time)
    if one_frame_target_index is not None:
        target_time += _ROPE_FRAME_RESCALE * one_frame_target_index
    slot_times = None
    if slot_indices is not None:
        slot_times = _one_frame_slot_times(target_time, slot_indices, index_shift)
        # The audio placeholder starts at slot 0, as it starts at the single
        # target of an unslotted one-frame sequence.
        target_time = float(slot_times[0])
    rotary_time = float(num_text_rows)
    for reference in references:
        if reference.kind == 0:
            rows = slice(cursor, cursor + reference.num_video_rows(patch_size))
            cursor = rows.stop
            video_indices.append(torch.arange(rows.start, rows.stop))
            frame_grid, _ = _frame_position_grid(
                reference.latent_height,
                reference.latent_width,
                patch_h,
                patch_w,
                density_scale,
            )
            position_ids[rows, 0] = rotary_time
            position_ids[rows, 1:] = frame_grid
            rotary_time += 1.0
        elif reference.kind == 2:
            rows = slice(cursor, cursor + reference.num_audio_rows)
            cursor = rows.stop
            audio_indices.append(torch.arange(rows.start, rows.stop))
            _fill_audio_positions(
                position_ids,
                rows,
                reference.num_audio_latents,
                rotary_time,
                target_width_grid,
            )
            rotary_time += float(reference.num_audio_latents)
        else:
            audio_rows = slice(cursor, cursor + reference.num_audio_rows)
            video_rows = slice(audio_rows.stop, audio_rows.stop + reference.num_video_rows(patch_size))
            cursor = video_rows.stop
            audio_indices.append(torch.arange(audio_rows.start, audio_rows.stop))
            video_indices.append(torch.arange(video_rows.start, video_rows.stop))
            frame_grid, width_grid = _frame_position_grid(
                reference.latent_height,
                reference.latent_width,
                patch_h,
                patch_w,
                density_scale,
            )
            _fill_audio_positions(position_ids, audio_rows, reference.num_audio_latents, rotary_time, width_grid)
            reference_time = target_time if reference.aligned_to_target else rotary_time
            frame_time = _temporal_position_grid(reference.num_latent_frames, reference_time)
            if reference.video_time_stride != 1.0:
                frame_time = (
                    reference_time + _temporal_position_grid(reference.num_latent_frames, 0.0) * reference.video_time_stride
                )
            position_ids[video_rows, 0] = frame_time.repeat_interleave(frame_grid.shape[0])
            position_ids[video_rows, 1:] = frame_grid.repeat(reference.num_latent_frames, 1)
            if not reference.aligned_to_target:
                rotary_time += _reference_time_span(reference)

    target_frame_time = slot_times if slot_times is not None else _temporal_position_grid(num_latent_frames, target_time)
    for guide in all_guides:
        anchor_time = target_time + _ROPE_FRAME_RESCALE * guide.frame_index
        if guide.num_video_latents:
            rows = slice(cursor, cursor + guide.num_video_rows(rows_per_target_frame))
            frame_time = _temporal_position_grid(guide.num_video_latents, anchor_time)
            position_ids[rows, 0] = frame_time.repeat_interleave(target_frame_grid.shape[0])
            position_ids[rows, 1:] = target_frame_grid.repeat(guide.num_video_latents, 1)
            video_indices.append(torch.arange(rows.start, rows.stop))
            cursor = rows.stop
        if guide.num_audio_latents:
            rows = slice(cursor, cursor + guide.num_audio_rows)
            _fill_audio_positions(position_ids, rows, guide.num_audio_latents, anchor_time, target_width_grid)
            audio_indices.append(torch.arange(rows.start, rows.stop))
            cursor = rows.stop

    target_audio_start = cursor
    target_video_start = target_audio_start + target_audio_rows
    _fill_audio_positions(
        position_ids,
        slice(target_audio_start, target_video_start),
        num_audio_latents,
        target_time,
        target_width_grid,
    )
    position_ids[target_video_start:, 0] = target_frame_time.repeat_interleave(target_frame_grid.shape[0])
    position_ids[target_video_start:, 1:] = target_frame_grid.repeat(num_latent_frames, 1)

    video_indices.append(torch.arange(target_video_start, sequence_length))
    audio_indices.append(torch.arange(target_audio_start, target_video_start))
    packed_video_indices = torch.cat(video_indices)
    packed_audio_indices = torch.cat(audio_indices)
    text_indices = torch.arange(num_text_rows)
    token_tags = torch.empty(sequence_length, dtype=torch.long)
    token_tags[:true_text_rows] = text_token_tags.to(device="cpu", dtype=torch.long)
    token_tags[true_text_rows:num_text_rows] = -1
    token_tags[packed_audio_indices] = int(MiniMaxH3TokenTag.AUDIO)
    token_tags[packed_video_indices] = int(MiniMaxH3TokenTag.VIDEO)
    return MiniMaxH3PackedSequence(
        sequence_length=sequence_length,
        position_ids=position_ids,
        token_tags=token_tags,
        video_indices=packed_video_indices,
        audio_indices=packed_audio_indices,
        text_indices=text_indices,
        num_condition_video_rows=num_reference_video_rows + num_guide_video_rows,
        num_condition_audio_rows=num_reference_audio_rows + num_guide_audio_rows,
    )


def _target_timestep_values(name: str, values: torch.Tensor, rows: int) -> torch.Tensor:
    """Validate a target-block timestep as either one shared value or one per row."""
    if values.numel() == 1 or values.numel() == rows:
        return values
    raise ValueError(f"H3 {name} timesteps must be a scalar or one value per target {name} row, got {values.numel()} for {rows}")


def build_row_timesteps(
    layout: MiniMaxH3PackedSequence,
    video_timestep: torch.Tensor,
    audio_timestep: torch.Tensor,
    condition_video_timestep: torch.Tensor | None = None,
    condition_audio_timestep: torch.Tensor | None = None,
    *,
    per_row_timesteps: bool = False,
    text_timestep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign video/audio times per row and return unique values plus row indices.

    By default each modality contributes one value shared by its whole target
    block, and anything else is rejected exactly as before.

    ``per_row_timesteps`` opts into the general form, where ``video_timestep``
    and ``audio_timestep`` may instead carry one value per target row of that
    modality. A single packed sequence can then span a range of noise levels --
    rising along the frame axis, pinned on an observed prefix, or drawn
    independently per token -- which the transformer already supports because it
    selects modulation through ``timestep_indices``. The opt-in exists so a
    caller cannot reach that behaviour by accidentally passing a vector whose
    length happens to match the row count.

    Rows that are neither target nor condition media, meaning the text prefix,
    follow ``text_timestep``. It defaults to the first video value, which is the
    shared value whenever the video block carries one.
    """
    if not per_row_timesteps and (video_timestep.numel() != 1 or audio_timestep.numel() != 1):
        raise ValueError("H3 T2VA packed forward requires one video and audio timestep")
    video_timestep = video_timestep.reshape(-1).to(torch.float32)
    audio_timestep = audio_timestep.reshape(-1).to(device=video_timestep.device, dtype=torch.float32)
    if video_timestep.numel() == 0 or audio_timestep.numel() == 0:
        raise ValueError("H3 packed forward requires at least one video and audio timestep")

    device = video_timestep.device
    video_indices = layout.video_indices.to(device)
    audio_indices = layout.audio_indices.to(device)
    target_video = video_indices[layout.num_condition_video_rows :]
    target_audio = audio_indices[layout.num_condition_audio_rows :]
    video_timestep = _target_timestep_values("video", video_timestep, int(target_video.numel()))
    audio_timestep = _target_timestep_values("audio", audio_timestep, int(target_audio.numel()))

    if text_timestep is None:
        base = video_timestep[0]
    else:
        text_timestep = text_timestep.reshape(-1).to(device=device, dtype=torch.float32)
        if text_timestep.numel() != 1:
            raise ValueError("H3 text rows require a single timestep")
        base = text_timestep[0]

    if layout.num_condition_video_rows:
        if condition_video_timestep is None or condition_video_timestep.numel() != 1:
            raise ValueError("H3 visual conditioning requires one video timestep")
        condition_video_timestep = condition_video_timestep.reshape(1).to(device=device, dtype=torch.float32)
    if layout.num_condition_audio_rows:
        if condition_audio_timestep is None or condition_audio_timestep.numel() != 1:
            raise ValueError("H3 reference-audio conditioning requires one timestep")
        condition_audio_timestep = condition_audio_timestep.reshape(1).to(device=device, dtype=torch.float32)

    if video_timestep.numel() == 1 and audio_timestep.numel() == 1:
        # Scalar fills: the unique set is just the handful of fill values, so
        # build it directly instead of sorting the full-length row vector.
        fills = [base.reshape(1)]
        video_fill_idx = audio_fill_idx = None
        if target_video.numel():
            video_fill_idx = len(fills)
            fills.append(video_timestep[:1])
        if target_audio.numel():
            audio_fill_idx = len(fills)
            fills.append(audio_timestep[:1])
        condition_video_idx = condition_audio_idx = None
        if layout.num_condition_video_rows:
            condition_video_idx = len(fills)
            fills.append(condition_video_timestep)
        if layout.num_condition_audio_rows:
            condition_audio_idx = len(fills)
            fills.append(condition_audio_timestep)
        fills = torch.cat(fills)
        unique = torch.unique(fills, sorted=True)
        inverse = torch.empty(layout.sequence_length, dtype=torch.long, device=device)
        inverse.fill_(torch.searchsorted(unique, fills[0]))
        if video_fill_idx is not None:
            inverse[target_video] = torch.searchsorted(unique, fills[video_fill_idx])
        if audio_fill_idx is not None:
            inverse[target_audio] = torch.searchsorted(unique, fills[audio_fill_idx])
        if layout.num_condition_video_rows:
            inverse[video_indices[: layout.num_condition_video_rows]] = torch.searchsorted(unique, fills[condition_video_idx])
        if layout.num_condition_audio_rows:
            inverse[audio_indices[: layout.num_condition_audio_rows]] = torch.searchsorted(unique, fills[condition_audio_idx])
        return unique, inverse

    row_timesteps = base.expand(layout.sequence_length).clone()
    row_timesteps[target_video] = video_timestep
    row_timesteps[target_audio] = audio_timestep
    if layout.num_condition_video_rows:
        row_timesteps[video_indices[: layout.num_condition_video_rows]] = condition_video_timestep[0]
    if layout.num_condition_audio_rows:
        row_timesteps[audio_indices[: layout.num_condition_audio_rows]] = condition_audio_timestep[0]
    return torch.unique(row_timesteps, sorted=True, return_inverse=True)
