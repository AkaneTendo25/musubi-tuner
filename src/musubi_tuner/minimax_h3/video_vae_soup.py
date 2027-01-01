"""Strict interpolation of stock-compatible MiniMax H3 video VAE checkpoints."""

import math

from safetensors.torch import load_file

from .component_loader import load_video_vae_decoder
from .video_vae_eval import _stock_checkpoint, _write_checkpoint, is_protected_stock_key, verify_protected_stock_tensors


def soup_video_vae_checkpoints(
    path_a,
    path_b,
    stock_path,
    out_path,
    *,
    alpha: float = 0.5,
    split_block: int | None = None,
    early_alpha: float | None = None,
    late_alpha: float | None = None,
    head_alpha: float | None = None,
    expected_protected_count: int | None = 121,
    verify_reload: bool = False,
    reload_device: str = "cpu",
) -> dict:
    """Blend floating weights in FP32, keeping the stock metadata and protected tensors."""
    early = 0.0 if early_alpha is None else early_alpha
    late = alpha if late_alpha is None else late_alpha
    head = late if head_alpha is None else head_alpha
    if not all(math.isfinite(x) for x in (alpha, early, late, head)):
        raise ValueError("Interpolation weights must be finite")
    stock, metadata = _stock_checkpoint(stock_path)
    a, b = load_file(path_a), load_file(path_b)
    for name, state in (("A", a), ("B", b)):
        if state.keys() != stock.keys():
            raise ValueError(f"{name}: missing={sorted(stock.keys() - state.keys())}, extra={sorted(state.keys() - stock.keys())}")
        for key, ref in stock.items():
            value = state[key]
            if value.shape != ref.shape or value.dtype != ref.dtype:
                raise ValueError(f"{name}: shape or dtype mismatch for {key}")
        verify_protected_stock_tensors(state, stock, expected_count=expected_protected_count, context=name)

    out = {}
    mixed = 0
    for key, ref in stock.items():
        if is_protected_stock_key(key):
            out[key] = ref
        elif not ref.is_floating_point():
            if not a[key].equal(b[key]):
                raise ValueError(f"Cannot interpolate differing non-floating tensor {key}")
            out[key] = a[key]
        else:
            weight = alpha
            if split_block is not None:
                weight = head
                if key.startswith("decoder.transformer_blocks."):
                    weight = early if int(key.split(".")[2]) < split_block else late
            out[key] = ((1 - weight) * a[key].float() + weight * b[key].float()).to(ref.dtype)
            mixed += 1
    count = verify_protected_stock_tensors(out, stock, expected_count=expected_protected_count)
    with _write_checkpoint(out_path, out, metadata) as temp:
        if verify_reload:
            load_video_vae_decoder(temp, device=reload_device)
    return {"mixed_count": mixed, "protected_count": count, "verified_reload": verify_reload}
