"""Disk cache for deterministic, pre-posterior H3 video VAE moments."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

if TYPE_CHECKING:
    from .video_vae import MiniMaxH3VideoEncoderModel

logger = logging.getLogger(__name__)


def _raw(tensor: torch.Tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()


def _identity(model: MiniMaxH3VideoEncoderModel) -> str:
    if model.checkpoint_identity is not None:
        return hashlib.sha256(repr(model.checkpoint_identity).encode()).hexdigest()
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(repr((name, tuple(value.shape), value.dtype)).encode())
        digest.update(_raw(value))
    return digest.hexdigest()


@contextmanager
def _atomic(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class VideoVAEChunkCache:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.hits = self.prefix5_hits = self.misses = 0

    def _path(self, key: str, suffix: str = ".safetensors") -> Path:
        return self.directory / key[:2] / (key + suffix)

    def _read(self, key: str, prefix: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor | None:
        path = self._path(key)
        try:
            with safe_open(path, framework="pt", device="cpu") as handle:
                metadata = handle.metadata() or {}
                if metadata.get("key") != key or metadata.get("prefix") != prefix:
                    raise ValueError("wrong chunk identity")
                value = handle.get_tensor("moments")
                if value.shape != shape or value.dtype != dtype:
                    raise ValueError("wrong moments shape or dtype")
                if hashlib.sha256(_raw(value)).hexdigest() != metadata.get("sha256"):
                    raise ValueError("moments checksum mismatch")
                return value
        except FileNotFoundError:
            return None
        except (OSError, SafetensorError, RuntimeError, ValueError) as exc:
            logger.warning("Ignoring invalid video VAE chunk %s: %s", path, exc)
            return None

    def _prefix(self, prefix: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor | None:
        path = self._path(prefix, ".index")
        try:
            key = path.read_text(encoding="ascii")
            if not re.fullmatch("[0-9a-f]{64}", key):
                raise ValueError("invalid chunk key")
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring invalid video VAE index %s: %s", path, exc)
            return None
        full = self._read(key, prefix, shape, dtype)
        if full is None:
            logger.debug("Dangling video VAE index %s", path)
            return None
        self.prefix5_hits += 1
        return full[:, :2]

    def encode_clip(self, model: MiniMaxH3VideoEncoderModel, clip: torch.Tensor, *, short_tail: bool) -> torch.Tensor:
        batch, _, frames, height, width = clip.shape
        spatial = model.spatial_compression_ratio
        temporal = model.temporal_compression_ratio
        device = clip.device
        autocast = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else None
        dtype = autocast or clip.dtype
        # CPU convolution kernels can change rounding with batch size. Preserve
        # the full execution shape on partial misses and isolate solo entries.
        context = (
            "h3-moments-v1",
            _identity(model),
            batch,
            str(device),
            torch.__version__,
            autocast,
            clip.stride(1) == 1,
            torch.backends.mkldnn.enabled,
            torch.backends.cudnn.enabled,
            torch.backends.cudnn.allow_tf32,
            model.tile_sample_min_height,
            model.tile_sample_min_width,
            model.tile_sample_min_overlap_height,
            model.tile_sample_min_overlap_width,
            model.clip_length,
            spatial,
            temporal,
        )
        full_shape = (48, (frames - 1) // temporal + 1, height // spatial, width // spatial)
        shape = (48, 2, *full_shape[2:]) if short_tail else full_shape

        def key_for(kind, pixels):
            digest = hashlib.sha256(repr((context, kind, tuple(pixels.shape), pixels.dtype)).encode())
            digest.update(_raw(pixels))
            return digest.hexdigest()

        items = []
        missing = []
        real = clip[:, :, :5] if short_tail else clip
        for i, pixels in enumerate(real.detach().to("cpu", memory_format=torch.contiguous_format)):
            prefix = key_for("tail5", pixels[:, :5])
            key = prefix if short_tail else key_for("full17", pixels)
            value = self._read(key, prefix, shape, dtype)
            if value is not None:
                self.hits += 1
            elif short_tail:
                value = self._prefix(prefix, full_shape, dtype)
            if value is None:
                missing.append((i, key, prefix))
            items.append(value)

        if missing:
            self.misses += len(missing)
            encoded = model._encode_clip(clip)
            if short_tail:
                encoded = encoded[:, :, :2]
            for i, key, prefix in missing:
                value = encoded[i].detach().cpu().contiguous()
                metadata = {"key": key, "prefix": prefix, "sha256": hashlib.sha256(_raw(value)).hexdigest()}
                with _atomic(self._path(key)) as temp:
                    save_file({"moments": value}, temp, metadata=metadata)
                if not short_tail:
                    with _atomic(self._path(prefix, ".index")) as temp:
                        temp.write_text(key, encoding="ascii")
                items[i] = encoded[i]
            if len(missing) == batch:
                return encoded
            return torch.stack([item.to(device) for item in items])
        return torch.stack(items).to(device)
