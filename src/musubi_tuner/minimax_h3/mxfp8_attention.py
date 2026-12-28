"""Opt-in MXFP8 training projections for the main H3 attention blocks."""

from __future__ import annotations

from collections import Counter, OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
from threading import RLock
from typing import NamedTuple
import weakref

import torch
from torch import Tensor

PROJECTIONS = {"qkv_proj": (21504, 5376), "out_proj": (5376, 7168)}
TMA_QKV_DW_MODE = "forward_dx_tma_qkv_dw"
MXFP8_DW_MODE = "forward_dx_dw"
VALID_MODES = ("forward", "forward_dx", TMA_QKV_DW_MODE, MXFP8_DW_MODE)


def _splitmix64(value: int) -> int:
    x = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


class _DwSrSeedStream:
    """Deterministic host-side stream of independent 31-bit Philox seeds for MXFP8 dW SR."""

    _DEFAULT_ROOT = 0x48334D5844575352

    def __init__(self, root: int = _DEFAULT_ROOT):
        self._lock = RLock()
        self._root = _splitmix64(root & 0xFFFFFFFFFFFFFFFF)
        self._counter = 0

    def seed(self, value: int) -> None:
        with self._lock:
            self._root = _splitmix64((int(value) ^ self._DEFAULT_ROOT) & 0xFFFFFFFFFFFFFFFF)
            self._counter = 0

    def next_pair(self) -> tuple[int, int]:
        with self._lock:
            idx = self._counter
            self._counter += 1
            root = self._root
        seed_g = _splitmix64(root ^ (idx * 2)) & 0x7FFFFFFF
        seed_x = _splitmix64(root ^ (idx * 2 + 1)) & 0x7FFFFFFF
        if seed_x == seed_g:
            seed_x = (seed_x + 1) & 0x7FFFFFFF
        return seed_g, seed_x

    def state_dict(self) -> dict[str, int]:
        with self._lock:
            return {"version": 1, "root": self._root, "counter": self._counter}

    def load_state_dict(self, state: dict[str, int]) -> None:
        validate_mxfp8_dw_rng_state_dict(state)
        with self._lock:
            self._root = state["root"] & 0xFFFFFFFFFFFFFFFF
            self._counter = state["counter"]


def validate_mxfp8_dw_rng_state_dict(state: dict[str, int]) -> None:
    if (
        not isinstance(state, dict)
        or type(state.get("version")) is not int
        or state["version"] != 1
        or type(state.get("root")) is not int
        or not 0 <= state["root"] < (1 << 64)
        or type(state.get("counter")) is not int
        or state["counter"] < 0
    ):
        raise ValueError("invalid MXFP8 dW SR RNG state")


_dw_sr_seeds = _DwSrSeedStream()


def seed_mxfp8_dw_rng(seed: int) -> None:
    """Reset the deterministic host-side seed stream used by MXFP8 dW stochastic rounding."""
    _dw_sr_seeds.seed(seed)


def mxfp8_dw_rng_state_dict() -> dict[str, int]:
    """Snapshot the MXFP8 dW stochastic-rounding seed stream for checkpoint resume."""
    return _dw_sr_seeds.state_dict()


def load_mxfp8_dw_rng_state_dict(state: dict[str, int]) -> None:
    """Restore the MXFP8 dW stochastic-rounding seed stream from checkpoint state."""
    _dw_sr_seeds.load_state_dict(state)


_DW_RNG_STATE_FILE = "h3_mxfp8_dw_rng.json"


def _read_mxfp8_dw_rng_state(input_dir) -> dict[str, int]:
    path = Path(input_dir) / _DW_RNG_STATE_FILE
    if not path.is_file():
        raise RuntimeError(f"missing MXFP8 dW SR RNG state: {_DW_RNG_STATE_FILE}")
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("cannot read MXFP8 dW SR RNG state") from exc
    validate_mxfp8_dw_rng_state_dict(state)
    return state


class _Mxfp8DwResumePrecheck:
    def __init__(self):
        self.pending = None

    def check(self, _models, input_dir):
        self.pending = None
        state = _read_mxfp8_dw_rng_state(input_dir)
        self.pending = (Path(input_dir).resolve(), state)

    def consume(self, input_dir):
        if self.pending is None or self.pending[0] != Path(input_dir).resolve():
            raise RuntimeError("MXFP8 dW resume precheck is missing or belongs to a different state")
        _, state = self.pending
        self.pending = None
        return state


def register_mxfp8_dw_resume_precheck(accelerator):
    """Prevalidate the MXFP8 dW RNG sidecar before weights or other states are mutated."""
    guard = _Mxfp8DwResumePrecheck()
    guard.handle = accelerator.register_load_state_pre_hook(guard.check)
    return guard


def register_mxfp8_dw_state_hooks(accelerator, *, resume_precheck=None):
    """Persist and restore the MXFP8 dW stochastic-rounding seed stream across checkpoint resume."""

    def save_hook(_models, _weights, output_dir):
        if accelerator.is_main_process:
            (Path(output_dir) / _DW_RNG_STATE_FILE).write_text(json.dumps(mxfp8_dw_rng_state_dict()), encoding="utf-8")

    def load_hook(_models, input_dir):
        state = _read_mxfp8_dw_rng_state(input_dir) if resume_precheck is None else resume_precheck.consume(input_dir)
        load_mxfp8_dw_rng_state_dict(state)

    return (accelerator.register_save_state_pre_hook(save_hook), accelerator.register_load_state_pre_hook(load_hook))


def register_mxfp8_dw_disabled_save_hook(accelerator):
    """Remove stale MXFP8 dW RNG sidecars when saving in a non-stochastic attention mode."""

    def save_hook(_models, _weights, output_dir):
        if accelerator.is_main_process:
            (Path(output_dir) / _DW_RNG_STATE_FILE).unlink(missing_ok=True)

    return accelerator.register_save_state_pre_hook(save_hook)


def preflight(device: torch.device, mode: str | None = None) -> None:
    """Reject unsupported systems before loading the transformer."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError("MXFP8 attention requires an SM120 CUDA device")
    try:
        from musubi_tuner.minimax_h3.mxfp8_attention_quant import validate_scaled_mm_api
    except ImportError as exc:
        raise RuntimeError("MXFP8 attention requires the PyTorch Triton runtime") from exc
    validate_scaled_mm_api()
    if mode == TMA_QKV_DW_MODE:
        _preflight_tma_qkv_dw(device)


def _preflight_tma_qkv_dw(device: torch.device) -> None:
    """Exercise the TMA descriptors used by QKV dW before loading the transformer."""
    try:
        from musubi_tuner.minimax_h3.tma_qkv_dw import BLOCK_K, BLOCK_M, BLOCK_N, TensorDescriptor
    except Exception as exc:
        raise RuntimeError("MXFP8 TMA QKV dW requires compatible Triton TensorDescriptor.from_tensor support") from exc

    outputs, inputs = PROJECTIONS["qkv_proj"]
    with torch.cuda.device(device):
        # Keep the probe tiny while retaining the real projection widths and
        # descriptor tile shapes. These are the same descriptors used by
        # weight_grad on every training batch.
        dy = torch.empty((128, outputs), device=device, dtype=torch.bfloat16)
        x = torch.empty((128, inputs), device=device, dtype=torch.bfloat16)
        try:
            TensorDescriptor.from_tensor(dy, [BLOCK_K, BLOCK_M])
            TensorDescriptor.from_tensor(x, [BLOCK_K, BLOCK_N])
        except Exception as exc:
            raise RuntimeError("MXFP8 TMA QKV dW requires compatible Triton TensorDescriptor.from_tensor support") from exc


def _round128(value: int) -> int:
    return (value + 127) // 128 * 128


class _ReplayScope:
    """Per-checkpoint-invocation token bounding MXFP8 forward weight reuse."""

    __slots__ = ("__weakref__",)


_active_replay_scope: ContextVar[_ReplayScope | None] = ContextVar("h3_mxfp8_replay_scope", default=None)


def new_mxfp8_replay_scope() -> _ReplayScope:
    """Create a token shared strictly by one checkpoint forward and its recompute."""
    return _ReplayScope()


@contextmanager
def mxfp8_replay_scope_context(scope: _ReplayScope | None):
    if scope is None:
        yield
        return
    token = _active_replay_scope.set(scope)
    try:
        yield
    finally:
        _active_replay_scope.reset(token)


class _WeightEntry(NamedTuple):
    scope: weakref.ReferenceType[_ReplayScope]
    owner: weakref.ReferenceType[Tensor]
    ptr: int
    layout: tuple
    packed: tuple[Tensor, Tensor]

    @property
    def nbytes(self):
        return self.packed[0].nbytes + self.packed[1].nbytes


class _WeightCache:
    """Checkpoint-replay forward packs, bounded by scope, payload bytes, and entry count."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self.entries: OrderedDict[tuple[int, int], _WeightEntry] = OrderedDict()
        self.lock = RLock()

    def clear(self):
        with self.lock:
            self.entries.clear()

    def retire(self, weight: Tensor):
        # Checkpoint unpacking may return a different Tensor sharing the parameter's
        # storage. Retire before fused Triton optimizer writes that don't bump _version.
        ptr = weight.data_ptr()
        with self.lock:
            for key, entry in list(self.entries.items()):
                if entry.ptr == ptr:
                    del self.entries[key]

    def pack(self, weight: Tensor, pack):
        scope = _active_replay_scope.get()
        if scope is None or self.max_bytes <= 0 or not weight.is_contiguous() or weight.is_inference():
            return pack(weight)
        key = (id(scope), id(weight))
        rows, cols = map(_round128, weight.shape)
        size = rows * (cols + cols // 32)  # E4M3 + E8M0, one byte each
        # A pack is produced and consumed on the same stream, including on hits.
        stream = torch.cuda.current_stream(weight.device).cuda_stream if weight.is_cuda else None
        ptr = weight.data_ptr()
        layout = (weight._version, weight.shape, weight.stride(), weight.dtype, weight.device, rows, cols, stream)

        def release(ref):
            with self.lock:
                entry = self.entries.get(key)
                if entry is not None and (entry.scope is ref or entry.owner is ref):
                    del self.entries[key]

        with self.lock:
            entry = self.entries.pop(key, None)
            if (
                entry is not None
                and entry.scope() is scope
                and entry.owner() is weight
                and entry.ptr == ptr
                and entry.layout == layout
            ):
                # Single-use replay consumption frees VRAM immediately and
                # prevents stale hits if storage is later rewritten via an alias.
                return entry.packed
            del entry
            if size > self.max_bytes:
                return pack(weight)
            # Evict before allocating the new pack. Eight entries fit at most
            # four H3 blocks even if the configured byte budget is very large.
            used = sum(item.nbytes for item in self.entries.values())
            while len(self.entries) >= 8 or used + size > self.max_bytes:
                used -= self.entries.popitem(last=False)[1].nbytes
            packed = pack(weight)
            self.entries[key] = _WeightEntry(weakref.ref(scope, release), weakref.ref(weight, release), ptr, layout, packed)
            return packed


# Opt in before importing this module, e.g. 512 MiB holds three QKV/Out pairs.
_weight_cache = _WeightCache(int(os.environ.get("MUSUBI_TUNER_H3_MXFP8_WEIGHT_CACHE_MIB") or 0) * 1024**2)


def mxfp8_weight_cache_enabled() -> bool:
    return _weight_cache.max_bytes > 0


def clear_mxfp8_weight_cache() -> None:
    """Release cached forward packs without changing the configured budget."""
    _weight_cache.clear()


def _native_mx(a: Tensor, weight: Tensor, *, cache_weight: bool = True) -> Tensor:
    """RNE both operands in blocks of 32; pad M/N/K and crop A @ W.T."""
    from musubi_tuner.minimax_h3.mxfp8_attention_quant import _mm, _pack

    rows, inner = a.shape
    outputs, weight_inner = weight.shape
    if inner != weight_inner:
        raise ValueError("MXFP8 attention contraction mismatch")
    packed_a = _pack(a)
    packed_weight = _weight_cache.pack(weight, _pack) if cache_weight else _pack(weight)
    return _mm(packed_a, packed_weight)[:rows, :outputs]


def _native_mx_dw(grad: Tensor, activation: Tensor, *, seed_g: int, seed_x: int) -> Tensor:
    """SR both transposed operands with independent seeds in blocks of 32; return G.T @ X."""
    from musubi_tuner.minimax_h3.mxfp8_attention_quant import _mm, _pack_transposed

    rows_g, outputs = grad.shape
    rows_x, inputs = activation.shape
    if rows_g != rows_x:
        raise ValueError("MXFP8 attention dW contraction mismatch")
    packed_g = _pack_transposed(grad, stochastic=True, seed=seed_g)
    packed_x = _pack_transposed(activation, stochastic=True, seed=seed_x)
    return _mm(packed_g, packed_x)[:outputs, :inputs]


@torch.library.custom_op("h3_mxfp8_attention::project", mutates_args=())
def project(x: Tensor, weight: Tensor, mx_dx: bool, tma_dw: bool = False, mx_dw: bool = False) -> Tensor:
    del mx_dx, tma_dw, mx_dw
    if x.ndim < 2 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError("MXFP8 attention requires compatible projection dimensions")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.device != weight.device:
        raise ValueError("MXFP8 attention requires same-device BF16 operands and BF16 autocast")
    return _native_mx(x.reshape(-1, weight.shape[1]), weight).reshape(*x.shape[:-1], weight.shape[0]).contiguous()


@project.register_fake
def _project_fake(x: Tensor, weight: Tensor, mx_dx: bool, tma_dw: bool = False, mx_dw: bool = False) -> Tensor:
    del mx_dx, tma_dw, mx_dw
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _qkv_dw_rejection_reason(g: Tensor, activation: Tensor) -> str | None:
    from musubi_tuner.minimax_h3 import tma_qkv_dw as tma

    if g.size(0) < tma.MIN_TMA_DW_TOKENS:
        return "below_min_tokens"
    if g.size(1) != 21504 or activation.size(1) != 5376:
        return "shape_mismatch"
    reason = tma._tma_dw_rejection_reason(g, activation, require_contiguous=False)
    if reason is None and (g.data_ptr() & 15 or activation.data_ptr() & 15):
        return "unaligned_ptr"
    return reason


@torch.library.custom_op("h3_mxfp8_attention::backward", mutates_args=())
def _backward(
    grad: Tensor, x: Tensor, weight: Tensor, mx_dx: bool, tma_dw: bool = False, mx_dw: bool = False
) -> tuple[Tensor, Tensor]:
    if _weight_cache.max_bytes > 0:
        _weight_cache.retire(weight)
    rows = x.numel() // x.shape[-1]
    g = grad.contiguous().reshape(rows, weight.shape[0])
    with torch.autocast(device_type=x.device.type, enabled=False):
        dx = (_native_mx(g, weight.t(), cache_weight=False) if mx_dx else g.mm(weight)).reshape_as(x).contiguous()
        activation = x.reshape(rows, weight.shape[1])
        if mx_dw:
            seed_g, seed_x = _dw_sr_seeds.next_pair()
            dw = _native_mx_dw(g, activation.contiguous(), seed_g=seed_g, seed_x=seed_x).contiguous()
            return dx, dw
        if tma_dw:
            from musubi_tuner.minimax_h3 import tma_qkv_dw as tma

            reason = _qkv_dw_rejection_reason(g, activation)
            if reason is None:
                dw = tma.weight_grad(g, activation.contiguous())
                tma.record_tma_dw_hit("mxfp8_attention")
                return dx, dw
            tma.record_tma_dw_fallback(reason, "mxfp8_attention")
        dw = g.t().mm(activation).contiguous()
    return dx, dw


@_backward.register_fake
def _backward_fake(
    grad: Tensor, x: Tensor, weight: Tensor, mx_dx: bool, tma_dw: bool = False, mx_dw: bool = False
) -> tuple[Tensor, Tensor]:
    del grad, mx_dx, tma_dw, mx_dw
    return torch.empty_like(x, memory_format=torch.contiguous_format), torch.empty_like(
        weight, memory_format=torch.contiguous_format
    )


def _setup_context(ctx, inputs, output) -> None:
    x, weight, mx_dx, tma_dw, mx_dw = inputs
    ctx.save_for_backward(x, weight)
    ctx.mx_dx = mx_dx
    ctx.tma_dw = tma_dw
    ctx.mx_dw = mx_dw


def _grad_rule(ctx, grad: Tensor):
    if torch.is_grad_enabled():
        raise RuntimeError("MXFP8 attention does not support higher-order gradients")
    x, weight = ctx.saved_tensors
    dx, dw = _backward(grad, x, weight, ctx.mx_dx, ctx.tma_dw, ctx.mx_dw)
    return dx if ctx.needs_input_grad[0] else None, dw if ctx.needs_input_grad[1] else None, None, None, None


torch.library.register_autograd(project, _grad_rule, setup_context=_setup_context)
torch.library.register_autocast(project, "cuda", torch.bfloat16)
torch.library.register_autocast(project, "cpu", torch.bfloat16)


def install(transformer, mode: str) -> None:
    """Wrap only stock main-block Linear projections, leaving parameters untouched."""
    if mode not in VALID_MODES:
        raise ValueError(f"unsupported MXFP8 attention mode: {mode}")
    if getattr(transformer, "checkpoint_keep", "none") not in {"none", "attention"}:
        raise ValueError("MXFP8 attention cannot use checkpoint keep=qkv/adaln/mlp")
    layers = []
    weight_ids = set()
    for block in transformer.blocks:
        attention = block.attn
        for name, shape in PROJECTIONS.items():
            layer = getattr(attention, name)
            forward = layer.forward
            if (
                type(layer) is not torch.nn.Linear
                or layer.bias is not None
                or tuple(layer.weight.shape) != shape
                or layer.weight.dtype != torch.bfloat16
                or not layer.weight.is_contiguous()
                or getattr(forward, "__self__", None) is not layer
                or getattr(forward, "__func__", None) is not torch.nn.Linear.forward
                or id(layer.weight) in weight_ids
            ):
                raise ValueError(f"MXFP8 attention requires an unwrapped, unaliased H3 {name} Linear")
            weight_ids.add(id(layer.weight))
            layers.append((attention, layer, forward, name == "qkv_proj"))
    references = Counter(id(parameter) for _, parameter in transformer.named_parameters(remove_duplicate=False))
    if not layers or any(references[id(layer.weight)] != 1 for _, layer, _, _ in layers):
        raise ValueError("MXFP8 attention requires nonempty blocks and unaliased projection weights")

    def wrap(attention, layer, original, is_qkv):
        def forward(value):
            if attention.training and torch.is_grad_enabled():
                return project(
                    value,
                    layer.weight,
                    mode != "forward",
                    mode == TMA_QKV_DW_MODE and is_qkv,
                    mode == MXFP8_DW_MODE,
                )
            return original(value)

        return forward

    for attention, layer, original, is_qkv in layers:
        layer.forward = wrap(attention, layer, original, is_qkv)
