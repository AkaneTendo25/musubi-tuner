# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Adapted from Hugging Face Diffusers PR #14355 at revision
# abc5e9bf71fd38f53cd471bc3acaa84bc5ecbfdc.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from musubi_tuner.minimax_h3.video_vae_chunk_cache import VideoVAEChunkCache


def _process_tiles(
    tiles: list[torch.Tensor],
    process: nn.Module,
    sample_batch_size: int,
    tile_batch_size: int = 2,
    channels_last_3d: bool = False,
) -> list[torch.Tensor]:
    results = []
    step = max(1, int(tile_batch_size))
    for start in range(0, len(tiles), step):
        chunk = tiles[start : start + step]
        try:
            batch = torch.cat(chunk, dim=0)
            if channels_last_3d:
                batch = batch.contiguous(memory_format=torch.channels_last_3d)
            output = process(batch)
            if channels_last_3d:
                output = output.contiguous()
        except torch.cuda.OutOfMemoryError:
            if len(chunk) == 1:
                raise
            if chunk[0].is_cuda:
                torch.cuda.empty_cache()
            for tile in chunk:
                item = tile.contiguous(memory_format=torch.channels_last_3d) if channels_last_3d else tile
                out = process(item)
                results.append(out.contiguous() if channels_last_3d else out)
        else:
            results.extend(output.split(sample_batch_size, dim=0))
    return results


class MiniMaxH3VideoCausalConv3d(nn.Conv3d):
    r"""
    3D convolution used throughout the MiniMax-H3 video encoder.

    Spatial padding is symmetric and uses `spatial_padding_mode` (`"reflect"` in the released checkpoint); temporal
    padding is causal, i.e. `kernel_size_t - 1` zero frames are prepended and nothing is appended.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        spatial_padding: int = 0,
        temporal_padding: int = 0,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=0)
        self.spatial_padding = spatial_padding
        self.temporal_padding = temporal_padding
        self.spatial_padding_mode = spatial_padding_mode
        self._preserve_channels_last_3d = False

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.spatial_padding > 0:
            padding = self.spatial_padding
            hidden_states = F.pad(hidden_states, (padding, padding, padding, padding, 0, 0), mode=self.spatial_padding_mode)
        if self.temporal_padding > 0:
            hidden_states = F.pad(hidden_states, (0, 0, 0, 0, self.temporal_padding, 0), mode="constant")
        if self._preserve_channels_last_3d and not hidden_states.is_contiguous(memory_format=torch.channels_last_3d):
            hidden_states = hidden_states.contiguous(memory_format=torch.channels_last_3d)
        return F.conv3d(hidden_states, self.weight, self.bias, stride=self.stride, padding=0, dilation=self.dilation)


class MiniMaxH3VideoGroupNorm(nn.GroupNorm):
    r"""
    Group normalization applied to each latent frame in isolation (`use_t_isolated_gn` in the original config): the
    temporal axis is folded into the batch axis so statistics never mix across frames.
    """

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        if hidden_states.is_contiguous(memory_format=torch.channels_last_3d):
            # (B, C, T, H, W) in NDHWC -> permute(0, 2, 1, 3, 4) -> reshape(B*T, C, H, W) is a zero-copy NHWC view.
            x4 = hidden_states.permute(0, 2, 1, 3, 4).reshape(batch_size * num_frames, num_channels, height, width)
            x4 = F.group_norm(x4, self.num_groups, self.weight, self.bias, self.eps)
            return x4.reshape(batch_size, num_frames, num_channels, height, width).permute(0, 2, 1, 3, 4)
        hidden_states = hidden_states.permute(0, 2, 1, 3, 4).contiguous()
        hidden_states = hidden_states.view(batch_size * num_frames, num_channels, 1, height, width)
        hidden_states = super().forward(hidden_states)
        hidden_states = hidden_states.view(batch_size, num_frames, num_channels, height, width)
        return hidden_states.permute(0, 2, 1, 3, 4).contiguous()


class MiniMaxH3VideoResnetBlock3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.norm1 = MiniMaxH3VideoGroupNorm(norm_num_groups, in_channels, eps=norm_eps, affine=True)
        self.conv1 = MiniMaxH3VideoCausalConv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )
        self.norm2 = MiniMaxH3VideoGroupNorm(norm_num_groups, out_channels, eps=norm_eps, affine=True)
        self.conv2 = MiniMaxH3VideoCausalConv3d(
            out_channels,
            out_channels,
            kernel_size=3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )
        self.conv_shortcut = None
        if in_channels != out_channels:
            self.conv_shortcut = MiniMaxH3VideoCausalConv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = F.silu(self.norm1(hidden_states))
        hidden_states = self.conv1(hidden_states)
        hidden_states = F.silu(self.norm2(hidden_states))
        hidden_states = self.conv2(hidden_states)
        if self.conv_shortcut is not None:
            residual = self.conv_shortcut(residual)
        return residual + hidden_states


class MiniMaxH3VideoDownsample3d(nn.Module):
    r"""
    Strided 3x3x3 downsampling convolution. A spatial stride of 2 is preceded by an asymmetric bottom/right pad of 1
    (the convolution itself carries no spatial padding), so the output is exactly `ceil(size / 2)`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temporal_stride: int = 1,
        spatial_stride: int = 2,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__()
        self.spatial_stride = spatial_stride
        self.spatial_padding_mode = spatial_padding_mode
        self.conv = MiniMaxH3VideoCausalConv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=(temporal_stride, spatial_stride, spatial_stride),
            spatial_padding=0,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.spatial_stride == 2:
            hidden_states = F.pad(hidden_states, (0, 1, 0, 1, 0, 0), mode=self.spatial_padding_mode)
        return self.conv(hidden_states)


class MiniMaxH3VideoDownBlock3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int,
        temporal_downsample_factor: int,
        spatial_downsample_factor: int,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                MiniMaxH3VideoResnetBlock3d(
                    in_channels=in_channels if i == 0 else out_channels,
                    out_channels=out_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    spatial_padding_mode=spatial_padding_mode,
                )
                for i in range(num_layers)
            ]
        )
        self.downsamplers = None
        if temporal_downsample_factor * spatial_downsample_factor > 1:
            self.downsamplers = nn.ModuleList(
                [
                    MiniMaxH3VideoDownsample3d(
                        out_channels,
                        out_channels,
                        temporal_stride=temporal_downsample_factor,
                        spatial_stride=spatial_downsample_factor,
                        spatial_padding_mode=spatial_padding_mode,
                    )
                ]
            )

        self.gradient_checkpointing = False

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = self._gradient_checkpointing_func(resnet, hidden_states)
            else:
                hidden_states = resnet(hidden_states)
        if self.downsamplers is not None:
            for downsampler in self.downsamplers:
                hidden_states = downsampler(hidden_states)
        return hidden_states


class MiniMaxH3VideoEncoder3d(nn.Module):
    r"""
    Causal 3D CNN encoder. `block_out_channels` gives the channel count of every level; the per-level
    `spatial_downsample_factors` / `temporal_downsample_factors` multiply out to the total compression ratios.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 48,
        block_out_channels: tuple[int, ...] = (128, 256, 256, 512, 512, 1024),
        layers_per_block: int = 2,
        spatial_downsample_factors: tuple[int, ...] = (2, 2, 2, 2, 1, 1),
        temporal_downsample_factors: tuple[int, ...] = (1, 2, 2, 1, 1, 1),
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__()

        self.conv_in = MiniMaxH3VideoCausalConv3d(
            in_channels,
            block_out_channels[0],
            kernel_size=3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )

        block_in_channels = (block_out_channels[0],) + tuple(block_out_channels[:-1])
        self.down_blocks = nn.ModuleList(
            [
                MiniMaxH3VideoDownBlock3d(
                    in_channels=block_in_channels[i],
                    out_channels=block_out_channels[i],
                    num_layers=layers_per_block,
                    temporal_downsample_factor=temporal_downsample_factors[i],
                    spatial_downsample_factor=spatial_downsample_factors[i],
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    spatial_padding_mode=spatial_padding_mode,
                )
                for i in range(len(block_out_channels))
            ]
        )

        self.norm_out = MiniMaxH3VideoGroupNorm(norm_num_groups, block_out_channels[-1], eps=norm_eps, affine=True)
        self.conv_out = MiniMaxH3VideoCausalConv3d(
            block_out_channels[-1],
            out_channels,
            kernel_size=3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.conv_in(hidden_states)
        for down_block in self.down_blocks:
            hidden_states = down_block(hidden_states)
        hidden_states = F.silu(self.norm_out(hidden_states))
        return self.conv_out(hidden_states)


class MiniMaxH3VideoEncoderModel(nn.Module):
    """Encoder-only MiniMax H3 video VAE used for deterministic training caches."""

    spatial_compression_ratio = 16
    temporal_compression_ratio = 4
    clip_length = 17
    token_drop = 3
    chunk_cache: VideoVAEChunkCache | None = None
    checkpoint_identity: tuple[str, int, int, int] | None = None

    def __init__(self, latents_mean: tuple[float, ...], latents_std: tuple[float, ...]) -> None:
        super().__init__()
        if len(latents_mean) != 24 or len(latents_std) != 24:
            raise ValueError("MiniMax H3 video latent statistics must contain 24 channels")
        self.encoder = MiniMaxH3VideoEncoder3d()
        self.quant_conv = nn.Conv3d(48, 48, kernel_size=1)
        self.register_buffer("latents_mean", torch.tensor(latents_mean, dtype=torch.float32), persistent=False)
        self.register_buffer("latents_std", torch.tensor(latents_std, dtype=torch.float32), persistent=False)
        self.tile_sample_min_height = 256
        self.tile_sample_min_width = 256
        self.tile_sample_min_overlap_height = 64
        self.tile_sample_min_overlap_width = 64
        self.encoder_tile_batch_size = 2
        self.encoder_channels_last_3d = False
        self.encoder_short_tail = False
        self._tile_fn_full: nn.Module | None = None
        self._tile_fn_tail: nn.Module | None = None

    def configure_fast_encode(
        self,
        *,
        tile_batch_size: int = 5,
        channels_last_3d: bool = True,
        short_tail: bool = True,
        compile_encoder: bool = True,
        compile_mode: str = "default",
    ) -> None:
        """Configure batched/channels_last_3d/short_tail/compiled inference for offline latent caching."""
        if int(tile_batch_size) < 1:
            raise ValueError(f"tile_batch_size must be >= 1, got {tile_batch_size}")
        self.encoder_tile_batch_size = int(tile_batch_size)
        self.encoder_channels_last_3d = bool(channels_last_3d)
        self.encoder_short_tail = bool(short_tail)
        for module in self.encoder.modules():
            if isinstance(module, MiniMaxH3VideoCausalConv3d):
                module._preserve_channels_last_3d = self.encoder_channels_last_3d
        if self.encoder_channels_last_3d:
            self.encoder.to(memory_format=torch.channels_last_3d)
            self.quant_conv.to(memory_format=torch.channels_last_3d)
        tile_module = nn.Sequential(self.encoder, self.quant_conv)
        if compile_encoder:
            self._tile_fn_full = torch.compile(tile_module, mode=compile_mode)
            # Keep a separate compiled graph for 5-frame causal tails so 17-frame full chunks never recompile.
            self._tile_fn_tail = torch.compile(tile_module, mode=compile_mode) if self.encoder_short_tail else self._tile_fn_full
        else:
            self._tile_fn_full = tile_module
            self._tile_fn_tail = tile_module

    def _safe_tile_batch_size(self, sample_batch_size: int, frames: int, tile_h: int, tile_w: int) -> int:
        # F.pad(..., mode="reflect") requires int32 tensor indexing (< 2^31 - 1 elements) at the 128-ch peak layer.
        base_channels = getattr(getattr(self.encoder, "conv_in", None), "out_channels", 128)
        per_tile_elems = max(1, int(sample_batch_size) * int(base_channels) * int(frames) * int(tile_h) * int(tile_w))
        max_safe = max(1, 2_000_000_000 // per_tile_elems)
        return min(max(1, int(getattr(self, "encoder_tile_batch_size", 2))), max_safe)

    def _run_tile_batch(self, tiles: list[torch.Tensor], fn: nn.Module, sample_batch_size: int) -> list[torch.Tensor]:
        tb = getattr(self, "encoder_tile_batch_size", 2)
        cl3d = getattr(self, "encoder_channels_last_3d", False)
        if tb == 2 and not cl3d:
            return _process_tiles(tiles, fn, sample_batch_size)
        frames, tile_h, tile_w = tiles[0].shape[-3:]
        safe_tb = self._safe_tile_batch_size(sample_batch_size, frames, tile_h, tile_w)
        return _process_tiles(tiles, fn, sample_batch_size, tile_batch_size=safe_tb, channels_last_3d=cl3d)

    def _split_tiles(self, length: int, tile_size: int, min_overlap: int) -> tuple[list[int], list[int], list[int]]:
        if tile_size >= length:
            return [0], [length], []
        num_tiles = math.ceil(length / tile_size)
        while tile_size * num_tiles - min_overlap * (num_tiles - 1) < length:
            num_tiles += 1
        overlaps = [min_overlap] * (num_tiles - 1)
        remaining = tile_size * num_tiles - sum(overlaps) - length
        for index in range(remaining // self.spatial_compression_ratio):
            overlaps[index % (num_tiles - 1)] += self.spatial_compression_ratio
        starts = [0]
        for overlap in overlaps:
            starts.append(starts[-1] + tile_size - overlap)
        return starts, [tile_size] * num_tiles, overlaps

    @staticmethod
    def _blend(left: torch.Tensor, right: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
        extent = min(left.shape[dim], right.shape[dim], extent)
        if extent == 0:
            return right
        positions = torch.arange(extent, device=right.device, dtype=right.dtype)
        shape = [1] * left.ndim
        shape[dim] = extent
        left_weight = (1 - positions / extent).view(shape)
        right_weight = (positions / extent).view(shape)
        left_slice = [slice(None)] * left.ndim
        left_slice[dim] = slice(-extent, None)
        right_slice = [slice(None)] * right.ndim
        right_slice[dim] = slice(0, extent)
        blended = left[tuple(left_slice)] * left_weight + right[tuple(right_slice)] * right_weight
        if extent == right.shape[dim]:
            return blended
        tail_slice = [slice(None)] * right.ndim
        tail_slice[dim] = slice(extent, None)
        return torch.cat((blended, right[tuple(tail_slice)]), dim=dim)

    def _stitch_tiles(
        self,
        tiles: list[list[torch.Tensor]],
        height_overlaps: list[int],
        width_overlaps: list[int],
    ) -> torch.Tensor:
        result_rows = []
        for row_index, row in enumerate(tiles):
            result_row = []
            for column_index, tile in enumerate(row):
                if row_index:
                    tile = self._blend(tiles[row_index - 1][column_index], tile, height_overlaps[row_index - 1], -2)
                if column_index:
                    tile = self._blend(row[column_index - 1], tile, width_overlaps[column_index - 1], -1)
                if row_index < len(tiles) - 1:
                    tile = tile[..., : -height_overlaps[row_index], :]
                if column_index < len(row) - 1:
                    tile = tile[..., :, : -width_overlaps[column_index]]
                result_row.append(tile)
            result_rows.append(torch.cat(result_row, dim=-1))
        return torch.cat(result_rows, dim=-2)

    def _encode_clip(self, pixels: torch.Tensor) -> torch.Tensor:
        height, width = pixels.shape[-2:]
        y_starts, y_lengths, y_overlaps = self._split_tiles(
            height, self.tile_sample_min_height, self.tile_sample_min_overlap_height
        )
        x_starts, x_lengths, x_overlaps = self._split_tiles(width, self.tile_sample_min_width, self.tile_sample_min_overlap_width)
        num_cols = len(x_starts)
        tiles = [
            pixels[..., y_start : y_start + y_length, x_start : x_start + x_length]
            for y_start, y_length in zip(y_starts, y_lengths)
            for x_start, x_length in zip(x_starts, x_lengths)
        ]
        fn = getattr(self, "_tile_fn_full", None) or nn.Sequential(self.encoder, self.quant_conv)
        encoded = self._run_tile_batch(tiles, fn, pixels.shape[0])
        rows = [encoded[row_start : row_start + num_cols] for row_start in range(0, len(encoded), num_cols)]
        latent_y_overlaps = [value // self.spatial_compression_ratio for value in y_overlaps]
        latent_x_overlaps = [value // self.spatial_compression_ratio for value in x_overlaps]
        return self._stitch_tiles(rows, latent_y_overlaps, latent_x_overlaps)

    def _encode_moments_batched(self, pixels: torch.Tensor) -> torch.Tensor:
        num_frames = pixels.shape[2]
        clip_len = self.clip_length
        rem = num_frames % clip_len
        use_short_tail = bool(getattr(self, "encoder_short_tail", False) and clip_len == 17 and self.token_drop == 3 and rem == 5)
        if not use_short_tail and rem:
            pad = pixels[:, :, -1:].repeat(1, 1, (-num_frames) % clip_len, 1, 1)
            pixels = torch.cat((pixels, pad), dim=2)
        full_chunks = (num_frames // clip_len) if use_short_tail else (pixels.shape[2] // clip_len)
        height, width = pixels.shape[-2:]
        y_starts, y_lengths, y_overlaps = self._split_tiles(
            height, self.tile_sample_min_height, self.tile_sample_min_overlap_height
        )
        x_starts, x_lengths, x_overlaps = self._split_tiles(width, self.tile_sample_min_width, self.tile_sample_min_overlap_width)
        num_rows, num_cols = len(y_starts), len(x_starts)
        tiles_per_chunk = num_rows * num_cols
        latent_y_overlaps = [value // self.spatial_compression_ratio for value in y_overlaps]
        latent_x_overlaps = [value // self.spatial_compression_ratio for value in x_overlaps]

        fn_full = getattr(self, "_tile_fn_full", None) or nn.Sequential(self.encoder, self.quant_conv)
        fn_tail = getattr(self, "_tile_fn_tail", None) or fn_full

        chunks = []
        if full_chunks > 0:
            full_tiles = [
                pixels[:, :, c * clip_len : (c + 1) * clip_len, y0 : y0 + yl, x0 : x0 + xl]
                for c in range(full_chunks)
                for y0, yl in zip(y_starts, y_lengths)
                for x0, xl in zip(x_starts, x_lengths)
            ]
            encoded_full = self._run_tile_batch(full_tiles, fn_full, pixels.shape[0])
            for c in range(full_chunks):
                chunk_enc = encoded_full[c * tiles_per_chunk : (c + 1) * tiles_per_chunk]
                rows = [chunk_enc[r * num_cols : (r + 1) * num_cols] for r in range(num_rows)]
                chunks.append(self._stitch_tiles(rows, latent_y_overlaps, latent_x_overlaps))

        if use_short_tail:
            tail_px = pixels[:, :, full_chunks * clip_len : full_chunks * clip_len + 5]
            tail_tiles = [
                tail_px[..., y0 : y0 + yl, x0 : x0 + xl]
                for y0, yl in zip(y_starts, y_lengths)
                for x0, xl in zip(x_starts, x_lengths)
            ]
            encoded_tail = self._run_tile_batch(tail_tiles, fn_tail, pixels.shape[0])
            rows = [encoded_tail[r * num_cols : (r + 1) * num_cols] for r in range(num_rows)]
            chunks.append(self._stitch_tiles(rows, latent_y_overlaps, latent_x_overlaps))

        moments = torch.cat(chunks, dim=2)
        return moments[:, :, : -self.token_drop] if self.token_drop and not use_short_tail else moments

    def encode_moments(self, pixels: torch.Tensor) -> torch.Tensor:
        if pixels.ndim != 5 or pixels.shape[1] != 3:
            raise ValueError(f"video pixels must have shape [B, 3, F, H, W], got {tuple(pixels.shape)}")
        cache = self.chunk_cache
        if (
            cache is not None
            and torch.is_grad_enabled()
            and (pixels.requires_grad or any(p.requires_grad for p in self.parameters()))
        ):
            cache = None
        fast_enabled = (
            cache is None
            and (
                getattr(self, "encoder_short_tail", False)
                or getattr(self, "encoder_channels_last_3d", False)
                or getattr(self, "encoder_tile_batch_size", 2) != 2
                or getattr(self, "_tile_fn_full", None) is not None
            )
            and type(self)._encode_clip is MiniMaxH3VideoEncoderModel._encode_clip
        )
        if fast_enabled:
            return self._encode_moments_batched(pixels)
        num_frames = pixels.shape[2]
        if num_frames % self.clip_length:
            pad = pixels[:, :, -1:].repeat(1, 1, (-num_frames) % self.clip_length, 1, 1)
            pixels = torch.cat((pixels, pad), dim=2)
        chunks = []
        short_tail = False
        for start in range(0, pixels.shape[2], self.clip_length):
            clip = pixels[:, :, start : start + self.clip_length]
            if cache is None:
                chunks.append(self._encode_clip(clip))
            else:
                short_tail = self.clip_length == 17 and num_frames - start == 5 and self.token_drop == 3
                chunks.append(cache.encode_clip(self, clip, short_tail=short_tail))
        moments = torch.cat(chunks, dim=2)
        return moments[:, :, : -self.token_drop] if self.token_drop and not short_tail else moments

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        moments = self.encode_moments(pixels)
        latent = moments.chunk(2, dim=1)[0].float()
        mean = self.latents_mean.view(1, -1, 1, 1, 1)
        std = self.latents_std.view(1, -1, 1, 1, 1)
        return (latent - mean) / std

    def encode_image(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode a still directly as one causal VAE frame.

        Image training must not route through :meth:`encode_moments`, which
        pads inputs to a 17-frame video clip. The released causal encoder can
        consume one frame directly; its final moments row is the image latent.
        """
        if pixels.ndim != 5 or pixels.shape[1] != 3 or pixels.shape[2] != 1:
            raise ValueError(f"image pixels must have shape [B, 3, 1, H, W], got {tuple(pixels.shape)}")
        moments = self._encode_clip(pixels)[:, :, -1:]
        latent = moments.chunk(2, dim=1)[0].float()
        mean = self.latents_mean.view(1, -1, 1, 1, 1)
        std = self.latents_std.view(1, -1, 1, 1, 1)
        return (latent - mean) / std

    def encode_reference(self, pixels: torch.Tensor, *, image: bool) -> torch.Tensor:
        """Encode FL2VA/Ref2VA visual conditioning with the released sampled-posterior recipe."""
        if pixels.ndim != 5 or pixels.shape[1] != 3:
            raise ValueError(f"reference pixels must have shape [B, 3, F, H, W], got {tuple(pixels.shape)}")
        moments = self._encode_clip(pixels) if image else self.encode_moments(pixels)
        latent_mean, latent_logvar = moments.chunk(2, dim=1)
        generator = torch.Generator(device="cpu").manual_seed(42)
        # Per-item noise shape broadcast over the batch: a stacked call then gives
        # every item the identical draw a solo call would produce from this seed,
        # which is what makes reference encodes batchable bit-exactly.
        noise = torch.randn(latent_mean.shape[1:], generator=generator, dtype=torch.float32).to(latent_mean.device)
        latent = latent_mean.float() + torch.exp(0.5 * latent_logvar.float().clamp(-30.0, 20.0)) * noise
        # Ref2VA intentionally rounds the posterior sample before normalization.
        latent = latent.to(torch.float16).float()
        mean = self.latents_mean.view(1, -1, 1, 1, 1)
        std = self.latents_std.view(1, -1, 1, 1, 1)
        return (latent - mean) / std


class MiniMaxH3VideoRotaryPosEmbed(nn.Module):
    """Three-axis rotary embedding used by the released ViT decoder."""

    def __init__(self, dim: int, theta: float = 100.0, num_axes: int = 3) -> None:
        super().__init__()
        if dim % (2 * num_axes):
            raise ValueError(f"rotary dimension {dim} must be divisible by {2 * num_axes}")
        inv_freq = 1.0 / theta ** torch.arange(0, 1, 2 * num_axes / dim, dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq.to(device=position_ids.device, dtype=torch.float32)
        angles = 2.0 * math.pi * position_ids[:, :, :, None] * inv_freq[None, None, None, :]
        angles = angles.flatten(2, 3).tile(2).unsqueeze(2)
        return angles.cos(), angles.sin()


class MiniMaxH3VideoDecoderAttention(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.norm_q = nn.RMSNorm(head_dim, eps=eps, elementwise_affine=False)
        self.norm_k = nn.RMSNorm(head_dim, eps=eps, elementwise_affine=False)
        self.to_qkv = nn.Linear(dim, 3 * heads * head_dim)
        self.to_out = nn.Linear(heads * head_dim, dim)

    @staticmethod
    def _rotary(hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rotary_dim = cos.shape[-1]
        rotary, remainder = hidden_states[..., :rotary_dim], hidden_states[..., rotary_dim:]
        first, second = rotary.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        return torch.cat((rotary * cos + rotated * sin, remainder), dim=-1)

    def forward(self, hidden_states: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        batch_size, sequence_length, _ = hidden_states.shape
        qkv = self.to_qkv(hidden_states).view(batch_size, sequence_length, self.heads, 3, self.head_dim)
        query, key, value = qkv.unbind(dim=3)
        query = self.norm_q(query.float()).to(query.dtype)
        key = self.norm_k(key.float()).to(key.dtype)
        cos, sin = rotary_emb
        if cos.dtype != query.dtype or sin.dtype != query.dtype:
            cos, sin = cos.to(query.dtype), sin.to(query.dtype)
        query = self._rotary(query, cos, sin)
        key = self._rotary(key, cos, sin)
        hidden_states = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
        )
        return self.to_out(hidden_states.transpose(1, 2).flatten(2, 3))


class MiniMaxH3VideoDecoderFeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, 2 * dim * mult)
        self.w2 = nn.Linear(dim * mult, dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate, value = self.w1(hidden_states).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * value)


ResidualDtypePolicy = Literal["default", "fp32_accum_cast", "cast_scale"]


class MiniMaxH3VideoDecoderTransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, ffn_mult: int = 4, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, eps=eps)
        self.attn = MiniMaxH3VideoDecoderAttention(dim, heads, head_dim, eps)
        self.scale1 = nn.Parameter(torch.zeros(dim))
        self.norm2 = nn.RMSNorm(dim, eps=eps)
        self.ff = MiniMaxH3VideoDecoderFeedForward(dim, ffn_mult)
        self.scale2 = nn.Parameter(torch.zeros(dim))
        self.residual_dtype_policy: ResidualDtypePolicy = "default"

    def _residual(self, x: torch.Tensor, update: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        if self.residual_dtype_policy == "fp32_accum_cast":
            return (x.float() + update.float() * scale.float()).to(x.dtype)
        if self.residual_dtype_policy == "cast_scale":
            scale = scale.to(x.dtype)
        return x + update * scale

    @staticmethod
    def _f32_weight(norm: nn.RMSNorm) -> torch.Tensor:
        weight = norm.weight
        if weight.requires_grad:
            return weight.float()
        key = (weight, weight._version, weight.device, weight.dtype)
        cached = getattr(norm, "_weight_f32", None)
        if cached is None or cached[0][0] is not weight or cached[0][1:] != key[1:]:
            cached = (key, weight.float())
            norm._weight_f32 = cached
        return cached[1]

    def forward(self, hidden_states: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        norm = F.rms_norm(
            hidden_states.float(),
            self.norm1.normalized_shape,
            self._f32_weight(self.norm1),
            self.norm1.eps,
        ).to(hidden_states.dtype)
        hidden_states = self._residual(hidden_states, self.attn(norm, rotary_emb), self.scale1)
        norm = F.rms_norm(
            hidden_states.float(),
            self.norm2.normalized_shape,
            self._f32_weight(self.norm2),
            self.norm2.eps,
        ).to(hidden_states.dtype)
        return self._residual(hidden_states, self.ff(norm), self.scale2)


class MiniMaxH3VideoViTDecoder3d(nn.Module):
    """Non-causal tiled ViT decoder with original Comfy checkpoint module names."""

    def __init__(
        self,
        in_channels: int = 24,
        out_channels: int = 3,
        patch_size: int = 16,
        patch_size_t: int = 4,
        num_layers: int = 36,
        num_attention_heads: int = 32,
        attention_head_dim: int = 64,
        num_register_tokens: int = 4,
        ffn_mult: int = 4,
        rope_theta: float = 100.0,
        rope_dim_ratio: float = 0.75,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        dim = num_attention_heads * attention_head_dim
        self.patch_size = patch_size
        self.patch_size_t = patch_size_t
        self.out_channels = out_channels
        self.num_register_tokens = num_register_tokens
        self.rope = MiniMaxH3VideoRotaryPosEmbed(int(attention_head_dim * rope_dim_ratio), theta=rope_theta)
        self.x_embedder = nn.Linear(in_channels, dim)
        self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, dim))
        self.transformer_blocks = nn.ModuleList(
            [
                MiniMaxH3VideoDecoderTransformerBlock(
                    dim,
                    num_attention_heads,
                    attention_head_dim,
                    ffn_mult,
                    norm_eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(dim, eps=norm_eps)
        self.proj_out = nn.Linear(dim, out_channels * patch_size_t * patch_size * patch_size)

        self.gradient_checkpointing: bool = False
        self.checkpoint_blocks: int = 0
        self.residual_dtype_policy: ResidualDtypePolicy = "default"
        self._rope_cache = {}
        self._rope_source = None

    def set_gradient_checkpointing(self, checkpoint_blocks: int | bool = True) -> None:
        count = len(self.transformer_blocks)
        if not isinstance(checkpoint_blocks, int) or (type(checkpoint_blocks) is int and not 0 <= checkpoint_blocks <= count):
            raise ValueError(f"checkpoint_blocks must be a bool or an integer in [0, {count}]")
        self.checkpoint_blocks = count if checkpoint_blocks is True else int(checkpoint_blocks)
        self.gradient_checkpointing = self.checkpoint_blocks > 0

    def set_residual_dtype_policy(self, policy: str) -> None:
        if policy not in ("default", "fp32_accum_cast", "cast_scale"):
            raise ValueError(f"Unknown residual dtype policy: {policy}")
        self.residual_dtype_policy = policy
        for block in self.transformer_blocks:
            block.residual_dtype_policy = policy

    def _rotary_embedding(self, frames, height, width, device, dtype):
        freq = self.rope.inv_freq
        # Inference tensors have no mutation counter. Avoid reusing unversioned frequencies.
        source = (freq, freq.device, None if freq.is_inference() else freq._version)
        previous = self._rope_source
        if previous is None or previous[0] is not freq or previous[1:] != source[1:] or freq.is_inference():
            self._rope_cache.clear()
            self._rope_source = source
        key = (frames, height, width, device, dtype)
        if key not in self._rope_cache:
            # A preview can populate this cache before a gradient-enabled forward.
            with torch.inference_mode(False), torch.no_grad():
                grids = [
                    2.0 * (torch.arange(0.5, n, dtype=torch.float32, device=device) / n) - 1.0 for n in (frames, height, width)
                ]
                positions = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).reshape(1, -1, 3)
                suffix = positions.new_zeros((1, self.num_register_tokens + 1, 3))
                cos, sin = self.rope(torch.cat((positions, suffix), dim=1))
                if len(self._rope_cache) >= 32:
                    self._rope_cache.pop(next(iter(self._rope_cache)))
                self._rope_cache[key] = (cos.to(dtype), sin.to(dtype))
        return self._rope_cache[key]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, channels, frames, height, width = hidden_states.shape
        hidden_states = hidden_states.permute(0, 2, 3, 4, 1).reshape(batch_size, frames * height * width, channels)
        hidden_states = self.x_embedder(hidden_states)
        num_patches = hidden_states.shape[1]
        rotary_emb = self._rotary_embedding(frames, height, width, hidden_states.device, hidden_states.dtype)
        register_tokens = self.register_tokens
        if self.residual_dtype_policy != "default":
            register_tokens = register_tokens.to(hidden_states.dtype)
        hidden_states = torch.cat(
            (hidden_states, register_tokens.expand(batch_size, -1, -1), torch.zeros_like(hidden_states[:, :1])), dim=1
        )
        for idx, block in enumerate(self.transformer_blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing and idx < self.checkpoint_blocks:
                hidden_states = torch.utils.checkpoint.checkpoint(block, hidden_states, rotary_emb, use_reentrant=False)
            else:
                hidden_states = block(hidden_states, rotary_emb)

        hidden_states = hidden_states[:, :num_patches]
        norm = self.norm_out
        if (
            self.residual_dtype_policy != "default"
            and hidden_states.dtype in (torch.float16, torch.bfloat16)
            and (norm.weight.dtype == torch.float32 or (norm.bias is not None and norm.bias.dtype == torch.float32))
        ):
            hidden_states = F.layer_norm(
                hidden_states.float(),
                norm.normalized_shape,
                norm.weight.float(),
                norm.bias.float() if norm.bias is not None else None,
                norm.eps,
            ).to(self.proj_out.weight.dtype)
        else:
            hidden_states = norm(hidden_states)
        hidden_states = self.proj_out(hidden_states)
        hidden_states = hidden_states.view(
            batch_size,
            frames,
            height,
            width,
            self.out_channels,
            self.patch_size_t,
            self.patch_size,
            self.patch_size,
        )
        hidden_states = hidden_states.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return hidden_states.reshape(
            batch_size,
            self.out_channels,
            frames * self.patch_size_t,
            height * self.patch_size,
            width * self.patch_size,
        )


class MiniMaxH3VideoDecoderModel(nn.Module):
    """Decoder-only MiniMax H3 video VAE with released temporal and spatial tiling."""

    spatial_compression_ratio = 16
    temporal_compression_ratio = 4
    clip_length = 17
    token_drop = 3

    def __init__(self, latents_mean: tuple[float, ...], latents_std: tuple[float, ...]) -> None:
        super().__init__()
        if len(latents_mean) != 24 or len(latents_std) != 24:
            raise ValueError("MiniMax H3 video latent statistics must contain 24 channels")
        self.post_quant_conv = nn.Conv3d(24, 24, 1)
        self.decoder = MiniMaxH3VideoViTDecoder3d()
        self.register_buffer("latents_mean", torch.tensor(latents_mean, dtype=torch.float32), persistent=False)
        self.register_buffer("latents_std", torch.tensor(latents_std, dtype=torch.float32), persistent=False)
        self.frame_pre_padding = (-self.clip_length) % self.temporal_compression_ratio
        self.tokens_chunk_size = math.ceil(self.clip_length / self.temporal_compression_ratio)
        self.token_overlap = (-self.token_drop) % self.tokens_chunk_size
        self.frame_overlap = max(
            self.token_overlap * self.temporal_compression_ratio - self.frame_pre_padding,
            0,
        )
        self.tile_sample_min_height = 256
        self.tile_sample_min_width = 256
        self.tile_sample_min_overlap_height = 64
        self.tile_sample_min_overlap_width = 64
        self.encoder_tile_batch_size = 2
        self.encoder_channels_last_3d = False
        self.encoder_short_tail = False
        self._tile_fn_full: nn.Module | None = None
        self._tile_fn_tail: nn.Module | None = None

    def configure_fast_encode(
        self,
        *,
        tile_batch_size: int = 5,
        channels_last_3d: bool = True,
        short_tail: bool = True,
        compile_encoder: bool = True,
        compile_mode: str = "default",
    ) -> None:
        """Configure batched/channels_last_3d/short_tail/compiled inference for offline latent caching."""
        if int(tile_batch_size) < 1:
            raise ValueError(f"tile_batch_size must be >= 1, got {tile_batch_size}")
        self.encoder_tile_batch_size = int(tile_batch_size)
        self.encoder_channels_last_3d = bool(channels_last_3d)
        self.encoder_short_tail = bool(short_tail)
        for module in self.encoder.modules():
            if isinstance(module, MiniMaxH3VideoCausalConv3d):
                module._preserve_channels_last_3d = self.encoder_channels_last_3d
        if self.encoder_channels_last_3d:
            self.encoder.to(memory_format=torch.channels_last_3d)
            self.quant_conv.to(memory_format=torch.channels_last_3d)
        tile_module = nn.Sequential(self.encoder, self.quant_conv)
        if compile_encoder:
            self._tile_fn_full = torch.compile(tile_module, mode=compile_mode)
            # Keep a separate compiled graph for 5-frame causal tails so 17-frame full chunks never recompile.
            self._tile_fn_tail = torch.compile(tile_module, mode=compile_mode) if self.encoder_short_tail else self._tile_fn_full
        else:
            self._tile_fn_full = tile_module
            self._tile_fn_tail = tile_module

    def _safe_tile_batch_size(self, sample_batch_size: int, frames: int, tile_h: int, tile_w: int) -> int:
        # F.pad(..., mode="reflect") requires int32 tensor indexing (< 2^31 - 1 elements) at the 128-ch peak layer.
        base_channels = getattr(getattr(self.encoder, "conv_in", None), "out_channels", 128)
        per_tile_elems = max(1, int(sample_batch_size) * int(base_channels) * int(frames) * int(tile_h) * int(tile_w))
        max_safe = max(1, 2_000_000_000 // per_tile_elems)
        return min(max(1, int(getattr(self, "encoder_tile_batch_size", 2))), max_safe)

    def _run_tile_batch(self, tiles: list[torch.Tensor], fn: nn.Module, sample_batch_size: int) -> list[torch.Tensor]:
        tb = getattr(self, "encoder_tile_batch_size", 2)
        cl3d = getattr(self, "encoder_channels_last_3d", False)
        if tb == 2 and not cl3d:
            return _process_tiles(tiles, fn, sample_batch_size)
        frames, tile_h, tile_w = tiles[0].shape[-3:]
        safe_tb = self._safe_tile_batch_size(sample_batch_size, frames, tile_h, tile_w)
        return _process_tiles(tiles, fn, sample_batch_size, tile_batch_size=safe_tb, channels_last_3d=cl3d)

    _split_tiles = MiniMaxH3VideoEncoderModel._split_tiles
    _blend = staticmethod(MiniMaxH3VideoEncoderModel._blend)

    def _stitch_tiles(
        self,
        tiles: list[list[torch.Tensor]],
        height_overlaps: list[int],
        width_overlaps: list[int],
        x_starts: list[int],
        x_lengths: list[int],
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Continuous 2D linear tile stitching matching upstream ComfyUI MiniMaxH3VideoVAE.tiled_decode."""
        canvas: torch.Tensor | None = None
        strip: torch.Tensor | None = None
        out_y = 0
        num_rows = len(tiles)
        for row_index, row in enumerate(tiles):
            new_strip: torch.Tensor | None = None
            left_tail: torch.Tensor | None = None
            out_x = 0
            tile_height = 0
            num_cols = len(row)
            for col_index, tile in enumerate(row):
                if row_index > 0:
                    assert strip is not None
                    x_start = x_starts[col_index]
                    x_len = x_lengths[col_index]
                    tile = self._blend(
                        strip[..., :, x_start : x_start + x_len],
                        tile,
                        height_overlaps[row_index - 1],
                        -2,
                    )
                if col_index > 0:
                    assert left_tail is not None
                    tile = self._blend(left_tail, tile, width_overlaps[col_index - 1], -1)
                if col_index < num_cols - 1:
                    x_ov = width_overlaps[col_index]
                    left_tail = tile[..., :, -x_ov:].clone()
                    tile = tile[..., :, :-x_ov]
                else:
                    left_tail = None
                if canvas is None:
                    canvas = torch.empty(*tile.shape[:-2], height, width, dtype=tile.dtype, device=tile.device)
                if row_index < num_rows - 1:
                    y_ov = height_overlaps[row_index]
                    if new_strip is None:
                        new_strip = torch.empty(*tile.shape[:-2], y_ov, width, dtype=tile.dtype, device=tile.device)
                    new_strip[..., :, out_x : out_x + tile.shape[-1]] = tile[..., -y_ov:, :]
                    tile = tile[..., :-y_ov, :]
                tile_height = tile.shape[-2]
                canvas[..., out_y : out_y + tile_height, out_x : out_x + tile.shape[-1]].copy_(tile)
                out_x += tile.shape[-1]
            strip = new_strip
            out_y += tile_height
        assert canvas is not None
        return canvas

    def _decode_clip(self, latents: torch.Tensor) -> torch.Tensor:
        height = latents.shape[-2] * self.spatial_compression_ratio
        width = latents.shape[-1] * self.spatial_compression_ratio
        y_starts, y_lengths, y_overlaps = self._split_tiles(
            height,
            self.tile_sample_min_height,
            self.tile_sample_min_overlap_height,
        )
        x_starts, x_lengths, x_overlaps = self._split_tiles(
            width,
            self.tile_sample_min_width,
            self.tile_sample_min_overlap_width,
        )
        ratio = self.spatial_compression_ratio
        num_cols = len(x_starts)
        tiles = [
            latents[
                ...,
                y_start // ratio : y_start // ratio + y_length // ratio,
                x_start // ratio : x_start // ratio + x_length // ratio,
            ]
            for y_start, y_length in zip(y_starts, y_lengths)
            for x_start, x_length in zip(x_starts, x_lengths)
        ]
        decoded = _process_tiles(tiles, nn.Sequential(self.post_quant_conv, self.decoder), latents.shape[0])
        rows = [decoded[row_start : row_start + num_cols] for row_start in range(0, len(decoded), num_cols)]
        return self._stitch_tiles(rows, y_overlaps, x_overlaps, x_starts, x_lengths, height, width)

    def _decode_temporal(self, latents: torch.Tensor) -> torch.Tensor:
        chunk_size = self.tokens_chunk_size
        temporal_ratio = self.temporal_compression_ratio
        chunk_frames = chunk_size * temporal_ratio
        num_tokens = latents.shape[2] + self.token_drop
        pad_tokens = (-num_tokens) % chunk_size
        num_chunks = (num_tokens + pad_tokens) // chunk_size - int(self.token_drop > 0)
        if num_chunks < 1:
            pad_tokens += chunk_size
            num_chunks = 1
        if pad_tokens:
            latents = torch.cat((latents, latents[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)), dim=2)

        decoded_chunks = []
        overlap = None
        for index in range(num_chunks):
            start = index * chunk_size
            clip = self._decode_clip(latents[:, :, start : start + chunk_size + self.token_overlap])
            for part in range(int(self.token_drop > 0) + 1):
                chunk = clip[:, :, part * chunk_frames : (part + 1) * chunk_frames]
                chunk = chunk[:, :, self.frame_pre_padding :]
                if part == 0:
                    if overlap is not None:
                        chunk = self._blend(overlap, chunk, self.frame_overlap, -3)
                    decoded_chunks.append(chunk)
                else:
                    overlap = chunk
        if overlap is not None:
            decoded_chunks.append(overlap)
        decoded = torch.cat(decoded_chunks, dim=2)
        if pad_tokens:
            intra_tail = self.clip_length % temporal_ratio
            tokens_before_pad = latents.shape[2] - pad_tokens
            pad_frames = sum(
                intra_tail if intra_tail and (tokens_before_pad + offset) % chunk_size == 0 else temporal_ratio
                for offset in range(pad_tokens)
            )
            decoded = decoded[:, :, :-pad_frames]
        return decoded

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode normalized ``[B, 24, T, H, W]`` latents into RGB values in ``[0, 1]``."""
        if latents.ndim != 5 or latents.shape[1] != 24:
            raise ValueError(f"video latents must have shape [B, 24, T, H, W], got {tuple(latents.shape)}")
        mean = self.latents_mean.view(1, -1, 1, 1, 1)
        std = self.latents_std.view(1, -1, 1, 1, 1)
        latents = latents.float() * std + mean
        one_frame = latents.shape[2] == 1
        if one_frame:
            # The temporal decoder needs context. A repeated token avoids the
            # severe scanline/color artifacts of decoding a solo token.
            latents = latents.repeat(1, 1, 2, 1, 1)
        device = latents.device
        # Keep the released FP16 weights file-backed on a CPU preview worker.
        cpu_half = device.type == "cpu" and self.post_quant_conv.weight.dtype == torch.float16
        # Training keeps the convolution in FP32 even when decoder matrices are BF16.
        if device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            video = self._decode_temporal(latents)
        else:
            cuda_bf16 = device.type == "cuda" and any(p.dtype == torch.bfloat16 for p in self.parameters())
            amp_dtype = torch.bfloat16 if cuda_bf16 else torch.float16
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda" or cpu_half):
                video = self._decode_temporal(latents)
        if one_frame:
            video = video[:, :, :1]
        pixel_mean = video.new_tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1, 1)
        pixel_std = video.new_tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, 3, 1, 1, 1)
        return (video.float() * pixel_std + pixel_mean).clamp(0.0, 1.0)


def decode_latent_window_raw(decoder_model: MiniMaxH3VideoDecoderModel, latents_7tok: torch.Tensor) -> torch.Tensor:
    """Decode seven normalized tokens to 22 RGB frames without clipping."""
    if latents_7tok.ndim != 5 or latents_7tok.shape[1:3] != (24, 7):
        raise ValueError("Expected latents with shape [B, 24, 7, H, W]")
    mean = decoder_model.latents_mean.float().view(1, -1, 1, 1, 1)
    std = decoder_model.latents_std.float().view(1, -1, 1, 1, 1)
    conv = decoder_model.post_quant_conv
    out = decoder_model.decoder(conv((latents_7tok.float() * std + mean).to(conv.weight.dtype)))
    video = torch.cat((out[:, :, 3:20], out[:, :, 23:28]), dim=2).float()
    pixel_mean = video.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
    pixel_std = video.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
    return video * pixel_std + pixel_mean


def decode_stitched_pair_raw(
    decoder_model: MiniMaxH3VideoDecoderModel,
    latents_a: torch.Tensor,
    latents_b: torch.Tensor,
    overlap_px: int,
    axis: Literal["x", "y"] = "x",
) -> torch.Tensor:
    """Decode two adjacent tiles in one batch and blend their shared strip."""
    if axis not in ("x", "y") or latents_a.shape != latents_b.shape:
        raise ValueError("Expected equal tile shapes and axis x or y")
    dim = -1 if axis == "x" else -2
    a, b = decode_latent_window_raw(decoder_model, torch.cat((latents_a, latents_b))).split(len(latents_a))
    if not 0 <= overlap_px <= a.size(dim):
        raise ValueError("Invalid tile overlap")
    head = a.narrow(dim, 0, a.size(dim) - overlap_px)
    return torch.cat((head, MiniMaxH3VideoDecoderModel._blend(a, b, overlap_px, dim)), dim=dim)
