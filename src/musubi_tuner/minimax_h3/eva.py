"""Bounded, fixed-rank EVA initialization for standard H3 LoRA adapters."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def centered_right_vectors(rows: torch.Tensor, rank: int) -> torch.Tensor:
    """Return the leading right singular vectors of centered activation rows."""
    if rows.ndim != 2 or not rows.is_floating_point():
        raise ValueError("EVA activation rows must be a floating point matrix")
    count, width = rows.shape
    if rank <= 0 or rank > width or rank >= count:
        raise ValueError("EVA rank must be positive, at most the feature width, and smaller than the row count")
    rows = rows.to(dtype=torch.float32)
    if not torch.isfinite(rows).all():
        raise ValueError("EVA activation rows must be finite")
    centered = rows - rows.mean(dim=0, keepdim=True)
    _, singular, vh = torch.linalg.svd(centered, full_matrices=False)
    tolerance = singular[0] * max(centered.shape) * torch.finfo(centered.dtype).eps
    if singular[rank - 1] <= tolerance:
        raise ValueError("EVA centered activation rows have insufficient numerical rank")
    return vh[:rank].contiguous()


class H3EVACapture:
    """Collect at most ``rows_per_forward`` valid rows per adapter and forward.

    Only stock H3 block Linear adapters are supported. Each event is held in CPU
    memory for one forward and then written as a safetensors shard. The pre-hook
    on the actual transformer supplies packed-token validity, not an assumed mask.
    """

    def __init__(self, directory: str | Path, transformer, network, rows_per_forward: int, seed: int, context=None):
        if rows_per_forward < 1:
            raise ValueError("EVA rows per forward must be positive")
        if getattr(network, "sds_enabled", False):
            raise ValueError("EVA capture requires standard LoRA")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.rows_per_forward = rows_per_forward
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.seed = seed
        self.context = context or {}
        self.handles = []
        self.events = []
        self.rows = None
        self.valid = None
        self.valid_indices = None
        self._pending = []
        self._pending_bytes = 0
        self._stream = None
        self._pool = None
        self.specs = {}
        modules = {"lora_unet_" + name.replace(".", "_"): module for name, module in transformer.named_modules()}
        adapters = network.unet_loras
        if not adapters:
            raise ValueError("EVA capture found no H3 LoRA adapters")
        for adapter in adapters:
            name = adapter.lora_name
            module = modules.get(name)
            if (
                not name.startswith("lora_unet_blocks_")
                or not isinstance(module, torch.nn.Linear)
                or adapter.split_dims is not None
                or adapter.nora != "off"
                or not isinstance(adapter.lora_down, torch.nn.Linear)
                or not isinstance(adapter.lora_up, torch.nn.Linear)
            ):
                raise ValueError(f"EVA capture supports only standard H3 block Linear adapters: {name}")
            if bool(torch.count_nonzero(adapter.lora_up.weight.detach())):
                raise ValueError(f"EVA capture requires zero B/up weights: {name}")
            if name in self.specs:
                raise ValueError(f"duplicate H3 adapter name: {name}")
            self.specs[name] = {"in_features": module.in_features, "out_features": module.out_features}
        # Install hooks only after all adapter validation succeeded.
        self.handles.append(transformer.register_forward_pre_hook(self._transformer_pre_hook, with_kwargs=True))
        for adapter in adapters:
            self.handles.append(adapter.lora_down.register_forward_pre_hook(self._adapter_hook(adapter.lora_name)))

    def _transformer_pre_hook(self, _module, args, kwargs):
        if self.rows is None:
            return
        if args or self.valid is not None:
            raise ValueError("EVA capture requires exactly one keyword-only H3 forward per event")
        tags = kwargs.get("token_tags")
        if not isinstance(tags, torch.Tensor) or tags.ndim not in (1, 2):
            raise ValueError("EVA capture requires packed H3 token_tags")
        if tags.ndim == 2 and tags.shape[0] != 1:
            raise ValueError("EVA capture requires a single-item batch")
        self.valid = tags.detach().reshape(-1).cpu() >= 0
        self.valid_indices = self.valid.nonzero(as_tuple=True)[0]
        if not self.valid_indices.numel():
            raise ValueError("EVA capture found no valid packed-token rows")

    # One reusable pinned slab, including the small CPU -> GPU index transfers.
    _pool_bytes = 32 << 20
    _pool_slots = 32

    def _flush_rows(self, *, discard=False):
        pooled = self._stream is not None
        if pooled:
            # perf-lint-ok: offline EVA calibration flushes its pinned host slab before CPU finiteness checks.
            self._stream.synchronize()
        self._stream = None
        self._pending_bytes = 0
        pending, self._pending = self._pending, []
        if discard:
            return
        for name in pending:
            rows, indices = self.rows[name]
            if not torch.isfinite(rows).all():
                raise ValueError(f"EVA adapter input contains non-finite rows: {name}")
            if pooled:
                self.rows[name] = (torch.empty_like(rows, pin_memory=False).copy_(rows), indices)

    def _queue_rows(self, name, value, indices):
        stream = torch.cuda.current_stream(value.device) if value.is_cuda else None
        index_bytes = indices.nbytes
        row_bytes = indices.numel() * value.shape[1] * value.element_size()
        size = (index_bytes + row_bytes + 7) // 8 * 8
        if self._pending and (
            self._stream != stream or len(self._pending) >= self._pool_slots or self._pending_bytes + size > self._pool_bytes
        ):
            self._flush_rows()
        # A single unusually large selection must not grow the pinned pool.
        if stream is None or size > self._pool_bytes:
            rows = value.index_select(0, indices.to(value.device)).cpu()
        else:
            if self._pool is None:
                self._pool = torch.empty(self._pool_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
            self._stream = stream
            start = self._pending_bytes
            split = start + index_bytes
            pinned_indices = self._pool[start:split].view(indices.dtype)
            pinned_indices.copy_(indices)
            selected = value.index_select(0, pinned_indices.to(value.device, non_blocking=True))
            rows = self._pool[split : split + row_bytes].view(value.dtype).view_as(selected)
            rows.copy_(selected, non_blocking=True)
        self.rows[name] = (rows, indices)
        self._pending.append(name)
        self._pending_bytes += min(size, self._pool_bytes)
        if size >= self._pool_bytes:
            self._flush_rows()

    def _adapter_hook(self, name):
        def capture(_module, args):
            if self.rows is None:
                return
            if self.valid is None or name in self.rows:
                raise ValueError(f"EVA capture requires one invocation per adapter: {name}")
            if len(args) != 1 or not isinstance(args[0], torch.Tensor):
                raise ValueError(f"EVA adapter input is not a single tensor: {name}")
            value = args[0].detach()
            if value.ndim == 3 and value.shape[0] == 1:
                value = value[0]
            if value.ndim != 2 or value.shape != (self.valid.numel(), self.specs[name]["in_features"]):
                raise ValueError(f"EVA adapter input does not match the packed H3 sequence: {name}")
            valid_indices = self.valid_indices
            count = min(self.rows_per_forward, valid_indices.numel())
            choice = torch.randperm(valid_indices.numel(), generator=self.generator)[:count]
            self._queue_rows(name, value, valid_indices[choice].contiguous())

        return capture

    @contextmanager
    def forward(self, provenance: dict):
        if self.rows is not None:
            raise RuntimeError("nested EVA capture is unsupported")
        self.rows = {}
        self.valid = None
        try:
            yield
            self._flush_rows()
            missing = self.specs.keys() - self.rows.keys()
            if self.valid is None or missing:
                raise ValueError(f"EVA capture did not observe every adapter: {sorted(missing)[:3]}")
            filename = f"{len(self.events):06d}.safetensors"
            tensors = {"token_valid": self.valid.contiguous()}
            for name, (rows, indices) in self.rows.items():
                tensors[f"{name}.rows"] = rows
                tensors[f"{name}.indices"] = indices
            save_file(tensors, str(self.directory / filename))
            self.events.append({"file": filename, "valid_rows": int(self.valid.sum()), **provenance})
        finally:
            self._flush_rows(discard=True)
            self.valid_indices = None
            self.rows = None
            self.valid = None

    def finish(self):
        if not self.events:
            raise ValueError("EVA capture has no completed forwards")
        manifest = {
            "format": "h3-eva-rows-v1",
            "seed": self.seed,
            "rows_per_forward": self.rows_per_forward,
            "context": self.context,
            "modules": self.specs,
            "events": self.events,
        }
        (self.directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self._pool = None


def build_eva_weights(
    capture_dir: str | Path,
    output: str | Path,
    *,
    rank: int,
    alpha: float,
    max_rows: int,
    device: str = "cpu",
) -> None:
    """SVD one projection at a time and write ordinary H3 LoRA safetensors."""
    if rank <= 0 or not math.isfinite(alpha) or alpha <= 0 or max_rows <= 0:
        raise ValueError("EVA rank, alpha and maximum row count must be positive")
    directory = Path(capture_dir)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "h3-eva-rows-v1" or not manifest.get("events") or not manifest.get("modules"):
        raise ValueError("invalid or empty EVA capture manifest")
    weights = {}
    for name, spec in manifest["modules"].items():
        width, out = int(spec["in_features"]), int(spec["out_features"])
        if rank > min(width, out):
            raise ValueError(f"EVA rank exceeds a projection dimension: {name}")
        parts = []
        total = 0
        for event in manifest["events"]:
            filename = event["file"]
            if Path(filename).name != filename:
                raise ValueError("invalid EVA shard path")
            with safe_open(str(directory / filename), framework="pt", device="cpu") as shard:
                rows = shard.get_tensor(f"{name}.rows")
                indices = shard.get_tensor(f"{name}.indices")
                valid = shard.get_tensor("token_valid")
            if rows.ndim != 2 or rows.shape[1] != width or indices.shape != (rows.shape[0],):
                raise ValueError(f"invalid EVA row shard for {name}")
            if (
                valid.ndim != 1
                or valid.dtype != torch.bool
                or int(valid.sum()) != event["valid_rows"]
                or indices.dtype != torch.int64
                or bool(((indices < 0) | (indices >= valid.numel())).any())
                or not bool(valid[indices].all())
            ):
                raise ValueError(f"invalid EVA row indices for {name}")
            total += rows.shape[0]
            if total > max_rows:
                raise ValueError(f"EVA row limit exceeded for {name}: {total} > {max_rows}")
            parts.append(rows)
        rows = torch.cat(parts, dim=0).to(device=device, dtype=torch.float32)
        vectors = centered_right_vectors(rows, rank).cpu()
        weights[f"{name}.lora_down.weight"] = vectors
        weights[f"{name}.lora_up.weight"] = torch.zeros((out, rank), dtype=torch.float32)
        weights[f"{name}.alpha"] = torch.tensor(float(alpha), dtype=torch.float32)
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(destination)
    provenance = [{key: value for key, value in event.items() if key != "file"} for event in manifest["events"]]
    save_file(
        weights,
        str(destination),
        metadata={"h3_eva": "centered fixed-rank; h3-eva-rows-v1", "h3_eva_provenance": json.dumps(provenance)},
    )
