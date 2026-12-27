"""Optional Miowtion FlashAttention-4 runtime for tiled H3 attention."""

from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from musubi_tuner.minimax_h3.miowtion_predictor import MiowtionTileLayout

MIOWTION_BACKENDS = ("flex", "auto", "fa4")


def normalize_miowtion_backend(backend: str | None) -> str:
    if backend is None:
        return "flex"
    if backend not in MIOWTION_BACKENDS:
        raise ValueError(f"Invalid Miowtion backend {backend!r}, expected one of {MIOWTION_BACKENDS}")
    return backend


def _load_miowtion_fa4():
    try:
        # Miowtion installs its SM8x support before loading FlashAttention in available().
        return import_module("miowtion.kernels.fa4"), None
    except (ImportError, RuntimeError, OSError) as exc:
        return None, f"Cannot load miowtion.kernels.fa4: {exc}"


def miowtion_fa4_available(device: torch.device | None = None) -> tuple[bool, str | None]:
    import torch

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return False, "Miowtion FA4 requires CUDA"
    fa4, reason = _load_miowtion_fa4()
    if fa4 is None:
        return False, reason
    try:
        if fa4.available(device):
            return True, None
    except (ImportError, RuntimeError, OSError) as exc:
        return False, f"Miowtion FA4 initialization failed on {device}: {exc}"
    try:
        unavailable_reason = getattr(fa4, "unavailable_reason", None)
        if callable(unavailable_reason):
            reason = unavailable_reason(device)
            if isinstance(reason, str) and reason.strip():
                return False, reason
    except Exception:
        pass  # Diagnostics are optional.
    return False, f"miowtion.kernels.fa4 is unavailable on {device}"


def miowtion_fa4_input_error(tensor: torch.Tensor) -> str | None:
    import torch

    if not tensor.is_cuda:
        return "Miowtion FA4 requires CUDA"
    if tensor.dtype not in (torch.bfloat16, torch.float16):
        return f"Miowtion FA4 requires bfloat16 or float16, got {tensor.dtype}"
    return None


def miowtion_fa4_block_sparse_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, keep: torch.Tensor, layout: MiowtionTileLayout
) -> torch.Tensor:
    """Run one head group through Miowtion's unbatched kernel."""
    import torch

    for tensor in (query, key, value):
        reason = miowtion_fa4_input_error(tensor)
        if reason:
            raise RuntimeError(reason)
    fa4, reason = _load_miowtion_fa4()
    if fa4 is None:
        raise RuntimeError(reason)
    fa4_layout = SimpleNamespace(
        n_tiles=layout.n_tiles,
        slot_valid=layout.slot_valid.to(dtype=torch.int32),
        full_tile=layout.full_tile,
        kv_ok=layout.valid_count > 0,
    )
    outputs = []
    for b in range(query.shape[0]):
        q, k, v = (tensor[b].transpose(0, 1).contiguous() for tensor in (query, key, value))
        outputs.append(fa4.block_sparse_attention(q, k, v, keep[b], fa4_layout).transpose(0, 1))
    return outputs[0].unsqueeze(0) if len(outputs) == 1 else torch.stack(outputs)
