"""Checkpoint-owned linear output cache with async pinned CPU slabs and 1-block H2D prefetch.

Under gradient checkpointing, recomputing a MiniMax H3 block re-runs its four main Linear
projections (``qkv_proj``, ``out_proj``, ``fc1``, ``fc2``) solely to reproduce activations
needed by downstream backward kernels (RoPE/attention, SwiGLU, gated residuals). Offloading
selected linear outputs to reusable pinned CPU slabs on a dedicated D2H stream during forward
and prefetching them one block ahead into a two-slot GPU staging ring during backward skips
those recompute GEMMs with bit-exact BF16 storage by default and minimal persistent VRAM.
"""

from __future__ import annotations

import math
import threading
import types
import weakref
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

LINEAR_CACHE_DTYPES = ("bf16", "fp8")
_GROUP = 128


def validate_linear_cache_dtype(dtype_mode: str) -> str:
    if dtype_mode not in LINEAR_CACHE_DTYPES:
        raise ValueError(f"unsupported --h3_linear_cache_dtype {dtype_mode!r}; expected one of {LINEAR_CACHE_DTYPES}")
    return dtype_mode


def _groups(shape):
    width = shape[-1] if shape else 1
    return ((width + _GROUP - 1) // _GROUP) * math.prod(shape[:-1])


if triton is not None:

    @triton.jit
    def _fp8_lc_pack_kernel(x, data, scales, count, WIDTH: tl.constexpr, G: tl.constexpr):
        group = tl.program_id(0) * G + tl.arange(0, G)
        per_row: tl.constexpr = (WIDTH + 127) // 128
        col = (group % per_row)[:, None] * 128 + tl.arange(0, 128)[None, :]
        offset = (group // per_row).to(tl.int64)[:, None] * WIDTH + col
        mask = (group < count)[:, None] & (col < WIDTH)
        v = tl.load(x + offset, mask, other=0.0).to(tl.float32)
        mag = tl.abs(v)
        peak = tl.max(tl.where(mag < float("inf"), mag, 0.0), 1)
        has_inf = tl.max((mag == float("inf")).to(tl.int32), 1) != 0
        # A negative scale reserves +/-448 for infinities only in affected groups.
        limit = tl.where(has_inf, 416.0, 448.0)
        scale = tl.where(peak == 0, 1.0, tl.maximum(tl.div_rn(peak, limit), 1.1754943508222875e-38))
        q = tl.div_rn(v, tl.broadcast_to(scale[:, None], G, 128))
        q = tl.maximum(-limit[:, None], tl.minimum(limit[:, None], q))
        q = tl.where(mag == float("inf"), tl.where(v < 0, -448.0, 448.0), q)
        tl.store(data + offset, tl.where(v != v, float("nan"), q).to(tl.float8e4nv), mask)
        tl.store(scales + group, tl.where(has_inf, -scale, scale), group < count)

    @triton.jit
    def _fp8_lc_unpack_kernel(data, scales, out, count, WIDTH: tl.constexpr, G: tl.constexpr):
        group = tl.program_id(0) * G + tl.arange(0, G)
        per_row: tl.constexpr = (WIDTH + 127) // 128
        col = (group % per_row)[:, None] * 128 + tl.arange(0, 128)[None, :]
        offset = (group // per_row).to(tl.int64)[:, None] * WIDTH + col
        mask = (group < count)[:, None] & (col < WIDTH)
        v = tl.load(data + offset, mask, other=0.0).to(tl.float32)
        scale = tl.load(scales + group, group < count, other=1.0)[:, None]
        value = v * tl.abs(scale)
        tl.store(out + offset, tl.where((scale < 0) & (tl.abs(v) == 448), v * float("inf"), value), mask)


def _fp8_views(buf, shape):
    # Scales first so even odd row widths keep the float32 view aligned.
    split = 4 * _groups(shape)
    return buf[split:].view(torch.float8_e4m3fn), buf[:split].view(torch.float32)


def _can_use_triton_fp8(device: torch.device) -> bool:
    return device.type == "cuda" and triton is not None and torch.cuda.get_device_capability(device) >= (8, 9)


def _pack_fp8(x, out: torch.Tensor | None = None):
    width = x.shape[-1] if x.ndim else 1
    count = _groups(x.shape)
    size = x.numel() + count * 4
    if out is None:
        buf = torch.empty(size, device=x.device, dtype=torch.uint8)
    else:
        if out.device != x.device or out.dtype != torch.uint8 or out.shape != (size,) or not out.is_contiguous():
            raise ValueError("FP8 pack requires a contiguous byte vector of the packed size on the input device")
        buf = out
    data, scales = _fp8_views(buf, x.shape)
    if _can_use_triton_fp8(x.device):
        with torch.cuda.device(x.device):
            _fp8_lc_pack_kernel[(triton.cdiv(count, 8),)](x.contiguous(), data, scales, count, width, 8)
    else:
        v = F.pad(x.float().reshape(-1, width), (0, -width % _GROUP)).reshape(count, _GROUP)
        peak = torch.where(v.isfinite(), v.abs(), 0.0).amax(1)
        has_inf = v.isinf().any(1)
        limit = torch.where(has_inf, 416.0, 448.0)
        scale = torch.where(peak == 0, 1.0, (peak / limit).clamp_min(torch.finfo(torch.float32).tiny))
        scales.copy_(torch.where(has_inf, -scale, scale))
        q = (v / scale[:, None]).clamp(-limit[:, None], limit[:, None])
        q = torch.where(v.isinf(), v.sign() * 448, q)
        data.copy_(q.view(-1, width + (-width % _GROUP))[:, :width].reshape(-1))
    return buf


def _unpack_fp8(buf, shape, dtype):
    width = shape[-1] if shape else 1
    data, scales = _fp8_views(buf, shape)
    if _can_use_triton_fp8(buf.device):
        out = torch.empty(shape, device=buf.device, dtype=dtype)
        with torch.cuda.device(buf.device):
            count = scales.numel()
            _fp8_lc_unpack_kernel[(triton.cdiv(count, 8),)](data, scales, out, count, width, 8)
        return out
    v = data.float().view(-1, width)
    s = scales.view(v.shape[0], -1).repeat_interleave(_GROUP, dim=1)[:, :width]
    value = torch.where((s < 0) & (v.abs() == 448), v * float("inf"), v * s.abs())
    return value.reshape(shape).to(dtype)


LINEAR_CACHE_MODES = ("out_fc2", "fc1", "ffn_out", "all")
LINEAR_CACHE_TAGS: dict[str, tuple[str, ...]] = {
    "out_fc2": ("out", "fc2"),
    "fc1": ("fc1",),
    "ffn_out": ("out", "fc1", "fc2"),
    "all": ("qkv", "out", "fc1", "fc2"),
}

_PINNED_GROWTH_MIB = 4
_GPU_STAGING_SLOTS = 2
_ALIGN_BYTES = 256
_SKIPPED = object()


def validate_linear_cache_mode(mode: str) -> str:
    if mode not in LINEAR_CACHE_MODES:
        raise ValueError(f"unsupported H3 linear cache mode {mode!r}; expected one of {LINEAR_CACHE_MODES}")
    return mode


def _align_up(nbytes: int, alignment: int = _ALIGN_BYTES) -> int:
    return ((nbytes + alignment - 1) // alignment) * alignment


def _pinned_capacity(numel: int, element_size: int) -> int:
    geometric = max(1 << max(numel - 1, 0).bit_length(), numel)
    quantum = _PINNED_GROWTH_MIB * (1 << 20)
    rounded_bytes = ((numel * element_size + quantum - 1) // quantum) * quantum
    rounded_elements = (rounded_bytes + element_size - 1) // element_size
    return min(geometric, rounded_elements)


@dataclass
class _PinnedSlab:
    storage: torch.Tensor
    owner: weakref.ReferenceType[_LinearOffloadHandle] | None = None
    last_read: torch.cuda.Event | None = None
    reserved: bool = False


@dataclass
class _LinearOffloadHandle:
    block_key: tuple[int, int, int]
    tag: str
    cpu: torch.Tensor
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    d2h_event: torch.cuda.Event | None
    slot: _PinnedSlab | None
    nbytes: int
    gpu: torch.Tensor | None = None
    h2d_event: torch.cuda.Event | None = None
    consumed: bool = False


@dataclass
class _D2HSlot:
    buf: torch.Tensor
    allocation_stream: torch.cuda.Stream
    d2h_event: torch.cuda.Event | None = None

    def retire(self) -> None:
        # The allocator can recycle storage on its original stream immediately
        # after the final reference drops, even if another stream calls release.
        if self.d2h_event is not None:
            self.allocation_stream.wait_event(self.d2h_event)
            self.d2h_event = None

    def __del__(self):
        # A forward may be abandoned before prefetch or explicit release.
        self.retire()


@dataclass
class _GpuStagingSlot:
    buf: torch.Tensor
    owner_key: tuple[int, int, int] | None = None
    owner_handles: list[_LinearOffloadHandle] = field(default_factory=list)
    free_event: torch.cuda.Event | None = None
    retired: bool = True

    def is_reusable(self) -> bool:
        if self.owner_key is None:
            return True
        return self.retired and all(h.consumed for h in self.owner_handles)


class LinearOutputOffloader:
    """Reusable pinned CPU slab pool + 2-slot GPU staging ring for checkpointed linear outputs."""

    def __init__(self, max_ram_gib: float = 0.0, dtype_mode: str = "bf16") -> None:
        self.dtype_mode = validate_linear_cache_dtype(dtype_mode)
        if max_ram_gib < 0.0:
            raise ValueError("H3 linear cache max_ram_gib must be non-negative")
        self._max_ram_bytes = int(max_ram_gib * (1024**3)) if max_ram_gib > 0.0 else 0
        self._lock = threading.Lock()
        self._pool: dict[tuple[int, str, torch.dtype], list[_PinnedSlab]] = {}
        self._handles_by_key: dict[tuple[int, int, int], list[_LinearOffloadHandle]] = {}
        self._prefetched_keys: set[tuple[int, int, int]] = set()
        self._forward_id = 0
        self._block_visits: dict[int, int] = {}
        self._pass_offloaded_bytes = 0
        self._last_block_key: tuple[int, int, int] | None = None
        self._prev_block_key: tuple[int, int, int] | None = None
        self._active_recompute_key: tuple[int, int, int] | None = None
        self._d2h_stream: torch.cuda.Stream | None = None
        self._h2d_stream: torch.cuda.Stream | None = None
        self._stream_device: torch.device | None = None
        self._pending_d2h_events: deque[torch.cuda.Event] = deque()
        self._d2h_slots: deque[_D2HSlot] = deque()
        self._gpu_slots: list[_GpuStagingSlot] = []
        self._gpu_slot_by_key: dict[tuple[int, int, int], _GpuStagingSlot] = {}
        self.recompute_hits = 0
        self.gpu_staging_fallbacks = 0

    def _ensure_streams(self, device: torch.device) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
        if self._d2h_stream is None or self._h2d_stream is None or self._stream_device != device:
            self._release_d2h_slots()
            self._d2h_stream = torch.cuda.Stream(device=device)
            self._h2d_stream = torch.cuda.Stream(device=device)
            self._stream_device = device
            self._gpu_slots.clear()
            self._gpu_slot_by_key.clear()
            self._pending_d2h_events.clear()
        return self._d2h_stream, self._h2d_stream

    def begin_forward(self) -> None:
        self._forward_id += 1
        self._block_visits.clear()
        self._pass_offloaded_bytes = 0
        self._last_block_key = None
        self._prev_block_key = None
        self._active_recompute_key = None
        self._handles_by_key.clear()
        self._prefetched_keys.clear()
        self._pending_d2h_events.clear()
        for slot in self._gpu_slots:
            if not slot.retired:
                if self.dtype_mode != "fp8" and self._stream_device is not None:
                    ev = torch.cuda.Event()
                    ev.record(torch.cuda.current_stream(self._stream_device))
                    slot.free_event = ev
                slot.retired = True
            for h in slot.owner_handles:
                if not h.consumed:
                    h.gpu = None
                    h.h2d_event = None
            slot.owner_key = None
            slot.owner_handles.clear()
        self._gpu_slot_by_key.clear()

    def _acquire_d2h_slot(self, nbytes: int, stream: torch.cuda.Stream) -> _D2HSlot:
        slot = self._d2h_slots.popleft() if len(self._d2h_slots) == _GPU_STAGING_SLOTS else None
        if slot is not None:
            slot.retire()
        if slot is None or slot.buf.numel() < nbytes or slot.allocation_stream != stream:
            slot = None  # Release the old storage before allocating a larger buffer.
            slot = _D2HSlot(torch.empty(nbytes, dtype=torch.uint8, device=stream.device), stream)
        self._d2h_slots.append(slot)
        return slot

    def _release_d2h_slots(self) -> None:
        for slot in self._d2h_slots:
            slot.retire()
        self._d2h_slots.clear()

    def release_gpu_staging(self) -> None:
        """Drop transient GPU staging buffers before inference/sampling/checkpointing."""
        self._release_d2h_slots()
        for handles in self._handles_by_key.values():
            for h in handles:
                h.gpu = None
                h.h2d_event = None
        for slot in self._gpu_slots:
            for h in slot.owner_handles:
                h.gpu = None
                h.h2d_event = None
        self._handles_by_key.clear()
        self._prefetched_keys.clear()
        self._pending_d2h_events.clear()
        self._gpu_slots.clear()
        self._gpu_slot_by_key.clear()
        self._active_recompute_key = None
        self._last_block_key = None
        self._prev_block_key = None

    def make_block_cache(
        self,
        block_index: int,
        tags: frozenset[str],
    ) -> LinearOutputCache:
        visit = self._block_visits.get(block_index, 0)
        self._block_visits[block_index] = visit + 1
        block_key = (self._forward_id, visit, block_index)
        prev_key = self._prev_block_key
        self._prev_block_key = block_key
        return LinearOutputCache(self, block_key, prev_key, tags)

    def offload(self, block_key: tuple[int, int, int], tag: str, tensor: torch.Tensor) -> _LinearOffloadHandle | None:
        detached = tensor.detach()
        nbytes = detached.numel() * detached.element_size()
        if nbytes == 0:
            return None
        if self.dtype_mode == "fp8":
            nbytes = detached.numel() + 4 * _groups(detached.shape)
        if self._max_ram_bytes > 0 and self._pass_offloaded_bytes + nbytes > self._max_ram_bytes:
            return None
        self._pass_offloaded_bytes += nbytes
        self._last_block_key = block_key

        src = detached if detached.is_contiguous() else detached.contiguous()
        if src.device.type != "cuda":
            if self.dtype_mode == "fp8":
                src = _pack_fp8(src)
            handle = _LinearOffloadHandle(
                block_key=block_key,
                tag=tag,
                cpu=src if self.dtype_mode == "fp8" else src.clone(),
                shape=tuple(detached.shape),
                dtype=detached.dtype,
                device=src.device,
                d2h_event=None,
                slot=None,
                nbytes=nbytes,
            )
            self._handles_by_key.setdefault(block_key, []).append(handle)
            return handle

        d2h_stream, _ = self._ensure_streams(src.device)
        compute_stream = torch.cuda.current_stream(src.device)
        staging = None
        if self.dtype_mode == "fp8":
            staging = self._acquire_d2h_slot(nbytes, compute_stream)
            src = _pack_fp8(src, out=staging.buf[:nbytes])
        block_index = block_key[2]
        pool_key = (block_index, tag, src.dtype)
        required = src.numel()
        with self._lock:
            slots = self._pool.setdefault(pool_key, [])
            slot = next((s for s in slots if not s.reserved and (s.owner is None or s.owner() is None)), None)
            if slot is None:
                slot = _PinnedSlab(torch.empty(0, dtype=src.dtype, device="cpu"), reserved=True)
                slots.append(slot)
            else:
                slot.reserved = True
        try:
            if slot.storage.numel() < required:
                capacity = _pinned_capacity(required, src.element_size())
                slot.storage = torch.empty(capacity, dtype=src.dtype, device="cpu", pin_memory=True)
            cpu_view = slot.storage[:required].view(src.shape)
            produced = torch.cuda.Event()
            produced.record(compute_stream)
            d2h_event = torch.cuda.Event()
            with torch.cuda.stream(d2h_stream):
                d2h_stream.wait_event(produced)
                if slot.last_read is not None:
                    d2h_stream.wait_event(slot.last_read)
                    slot.last_read = None
                cpu_view.copy_(src, non_blocking=True)
                d2h_event.record(d2h_stream)
            if staging is None:
                src.record_stream(d2h_stream)
            else:
                staging.d2h_event = d2h_event
            handle = _LinearOffloadHandle(
                block_key=block_key,
                tag=tag,
                cpu=cpu_view,
                shape=tuple(detached.shape),
                dtype=detached.dtype,
                device=src.device,
                d2h_event=d2h_event,
                slot=slot,
                nbytes=nbytes,
            )
            with self._lock:
                slot.owner = weakref.ref(handle)
                slot.reserved = False
        except BaseException:
            with self._lock:
                slot.reserved = False
            raise
        self._handles_by_key.setdefault(block_key, []).append(handle)
        return handle

    def note_block_forward_done(self, block_key: tuple[int, int, int], device: torch.device) -> None:
        """Bound in-flight D2H activation memory to 1 block without blocking forward compute."""
        if device.type != "cuda" or self._d2h_stream is None:
            return
        if block_key not in self._handles_by_key:
            return
        ev = torch.cuda.Event()
        ev.record(self._d2h_stream)
        if self._pending_d2h_events:
            torch.cuda.current_stream(device).wait_event(self._pending_d2h_events.popleft())
        self._pending_d2h_events.append(ev)

    def prefetch_last_block(self) -> None:
        # Return pack buffers before allocating backward staging. Each handle
        # retains its own completion event for H2D, even across nested forwards.
        self._release_d2h_slots()
        if self._last_block_key is not None:
            self.prefetch_block(self._last_block_key)

    def retire_active_block(self, new_block_key: tuple[int, int, int]) -> None:
        prev_key = self._active_recompute_key
        if prev_key is not None and prev_key != new_block_key:
            slot = self._gpu_slot_by_key.get(prev_key)
            if slot is not None:
                if self.dtype_mode != "fp8" and self._stream_device is not None:
                    ev = torch.cuda.Event()
                    ev.record(torch.cuda.current_stream(self._stream_device))
                    slot.free_event = ev
                slot.retired = True
        self._active_recompute_key = new_block_key

    def _acquire_gpu_slot(
        self,
        block_key: tuple[int, int, int],
        total_bytes: int,
        device: torch.device,
    ) -> _GpuStagingSlot | None:
        chosen: _GpuStagingSlot | None = None
        for slot in self._gpu_slots:
            if slot.is_reusable():
                chosen = slot
                break
        allocated = False
        if chosen is None and len(self._gpu_slots) < _GPU_STAGING_SLOTS:
            chosen = _GpuStagingSlot(buf=torch.empty(total_bytes, dtype=torch.uint8, device=device))
            self._gpu_slots.append(chosen)
            allocated = True
        if chosen is None:
            return None
        if chosen.owner_key is not None:
            self._gpu_slot_by_key.pop(chosen.owner_key, None)
        if chosen.buf.numel() < total_bytes:
            chosen.buf = torch.empty(total_bytes, dtype=torch.uint8, device=device)
            allocated = True
        if allocated:
            # A freshly allocated buffer from the caching allocator on compute_stream
            # may alias memory whose prior compute_stream kernels are still in flight.
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(device))
            chosen.free_event = ev
        chosen.owner_key = block_key
        chosen.owner_handles = []
        chosen.retired = False
        self._gpu_slot_by_key[block_key] = chosen
        return chosen

    def prefetch_block(self, block_key: tuple[int, int, int]) -> None:
        if block_key in self._prefetched_keys:
            return
        handles = self._handles_by_key.get(block_key)
        if not handles:
            return
        pending = [h for h in handles if not h.consumed and h.gpu is None]
        if not pending:
            self._prefetched_keys.add(block_key)
            return
        device = pending[0].device
        if device.type != "cuda":
            self._prefetched_keys.add(block_key)
            return

        _, h2d_stream = self._ensure_streams(device)
        self._prefetched_keys.add(block_key)

        offsets: list[int] = []
        cursor = 0
        for h in pending:
            offsets.append(cursor)
            cursor += _align_up(h.nbytes)

        slot = self._acquire_gpu_slot(block_key, cursor, device)
        if slot is not None:
            with torch.cuda.stream(h2d_stream):
                if slot.free_event is not None:
                    h2d_stream.wait_event(slot.free_event)
                    slot.free_event = None
                for h, offset in zip(pending, offsets):
                    if h.d2h_event is not None:
                        h2d_stream.wait_event(h.d2h_event)
                    view = slot.buf[offset : offset + h.nbytes].view(h.cpu.dtype).view(h.cpu.shape)
                    view.copy_(h.cpu, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(h2d_stream)
                    h.gpu = view
                    h.h2d_event = ev
                    if h.slot is not None:
                        h.slot.last_read = ev
                slot.buf.record_stream(h2d_stream)
                slot.owner_handles.extend(pending)
        else:
            self.gpu_staging_fallbacks += 1
            with torch.cuda.stream(h2d_stream):
                for h in pending:
                    if h.d2h_event is not None:
                        h2d_stream.wait_event(h.d2h_event)
                    buf = torch.empty_like(h.cpu, device=h.device)
                    buf.copy_(h.cpu, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(h2d_stream)
                    h.gpu = buf
                    h.h2d_event = ev
                    if h.slot is not None:
                        h.slot.last_read = ev

    def materialize(self, handle: _LinearOffloadHandle) -> torch.Tensor:
        if handle.device.type != "cuda":
            handle.consumed = True
            return _unpack_fp8(handle.cpu, handle.shape, handle.dtype) if self.dtype_mode == "fp8" else handle.cpu
        if handle.gpu is None:
            self.prefetch_block(handle.block_key)
            if handle.gpu is None:
                # Single-handle fallback if block was already partially prefetched before.
                _, h2d_stream = self._ensure_streams(handle.device)
                with torch.cuda.stream(h2d_stream):
                    if handle.d2h_event is not None:
                        h2d_stream.wait_event(handle.d2h_event)
                    buf = torch.empty_like(handle.cpu, device=handle.device)
                    buf.copy_(handle.cpu, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(h2d_stream)
                handle.gpu = buf
                handle.h2d_event = ev
                if handle.slot is not None:
                    handle.slot.last_read = ev

        assert handle.gpu is not None and handle.h2d_event is not None
        compute_stream = torch.cuda.current_stream(handle.device)
        compute_stream.wait_event(handle.h2d_event)
        result = handle.gpu
        result.record_stream(compute_stream)
        if self.dtype_mode == "fp8":
            # Reuse is safe as soon as the last unpack has read the packed bytes.
            # Chain readers even if checkpoint execution switches compute streams.
            slot = self._gpu_slot_by_key.get(handle.block_key)
            if slot is not None and slot.free_event is not None:
                compute_stream.wait_event(slot.free_event)
            result = _unpack_fp8(result, handle.shape, handle.dtype)
            if slot is not None:
                slot.free_event = compute_stream.record_event()
        handle.gpu = None
        handle.h2d_event = None
        handle.consumed = True
        return result

    @property
    def pooled_bytes(self) -> int:
        with self._lock:
            return sum(s.storage.nbytes for slots in self._pool.values() for s in slots)

    @property
    def gpu_staging_bytes(self) -> int:
        return sum(s.buf.nbytes for s in self._gpu_slots) + sum(s.buf.nbytes for s in self._d2h_slots)


class LinearOutputCache:
    """Checkpoint-closure-owned linear cache state for one block invocation."""

    def __init__(
        self,
        offloader: LinearOutputOffloader,
        block_key: tuple[int, int, int],
        prev_block_key: tuple[int, int, int] | None,
        tags: frozenset[str],
    ) -> None:
        self.offloader = offloader
        self.block_key = block_key
        self.prev_block_key = prev_block_key
        self.tags = tags
        self.handles: dict[str, deque[object]] = {}
        self._recorded = False
        self._context_depth = 0
        self._prefetched_prev = False

    def has_pending_recompute(self) -> bool:
        return self._recorded and any(entry is not _SKIPPED for queue in self.handles.values() for entry in queue)

    def on_recompute_enter(self) -> None:
        self.offloader.retire_active_block(self.block_key)
        if not self._prefetched_prev and self.prev_block_key is not None:
            self._prefetched_prev = True
            self.offloader.prefetch_block(self.prev_block_key)


_active_linear_cache: ContextVar[LinearOutputCache | None] = ContextVar("h3_linear_output_cache", default=None)


@contextmanager
def linear_cache_context(cache: LinearOutputCache | None):
    token = _active_linear_cache.set(cache)
    if cache is not None:
        cache._context_depth += 1
    try:
        yield
    except BaseException:
        if cache is not None:
            cache._context_depth -= 1
        _active_linear_cache.reset(token)
        raise
    else:
        if cache is not None:
            cache._context_depth -= 1
            if cache._context_depth == 0:
                cache._recorded = True
        _active_linear_cache.reset(token)


class _CachedLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        cache: LinearOutputCache,
        tag: str,
        tma_dw: bool = False,
    ) -> torch.Tensor:
        device_type = x.device.type
        if torch.is_autocast_enabled(device_type):
            compute_dtype = torch.get_autocast_dtype(device_type)
            x_in = x.to(compute_dtype) if x.dtype != compute_dtype else x
            w_in = weight.to(compute_dtype) if weight.dtype != compute_dtype else weight
            b_in = (bias.to(compute_dtype) if bias.dtype != compute_dtype else bias) if bias is not None else None
        else:
            x_in, w_in, b_in = x, weight, bias

        if not cache._recorded:
            out = F.linear(x_in, w_in, b_in)
            offloaded = cache.offloader.offload(cache.block_key, tag, out)
            cache.handles.setdefault(tag, deque()).append(offloaded if offloaded is not None else _SKIPPED)
            ret = out.view_as(out)
        else:
            queue = cache.handles.get(tag)
            entry = queue.popleft() if queue else _SKIPPED
            if entry is _SKIPPED:
                out = F.linear(x_in, w_in, b_in)
                ret = out.view_as(out)
            else:
                assert isinstance(entry, _LinearOffloadHandle)
                cache.on_recompute_enter()
                cache.offloader.recompute_hits += 1
                out = cache.offloader.materialize(entry)
                ret = out.view_as(out)

        if ctx.needs_input_grad[1]:
            ctx.save_for_backward(x_in, w_in)
            ctx.saved_x = True
        else:
            ctx.save_for_backward(w_in)
            ctx.saved_x = False
        ctx.has_bias = bias is not None
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype if bias is not None else None
        ctx.tma_dw = tma_dw
        return ret

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.saved_x:
            x_in, w_in = ctx.saved_tensors
        else:
            (w_in,) = ctx.saved_tensors
            x_in = None
        g = grad_output.to(w_in.dtype) if grad_output.dtype != w_in.dtype else grad_output
        grad_x = grad_w = grad_b = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.matmul(g, w_in)
            if grad_x.dtype != ctx.x_dtype:
                grad_x = grad_x.to(ctx.x_dtype)
        if ctx.needs_input_grad[1]:
            g2 = g.reshape(-1, w_in.shape[0])
            x2 = x_in.reshape(-1, w_in.shape[1])
            if ctx.tma_dw:
                from musubi_tuner.minimax_h3.tma_qkv_dw import compute_weight_grad

                grad_w = compute_weight_grad(g2, x2)
            else:
                grad_w = torch.matmul(g2.t(), x2)
            if grad_w.dtype != ctx.w_dtype:
                grad_w = grad_w.to(ctx.w_dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_b = g.reshape(-1, w_in.shape[0]).sum(dim=0)
            if ctx.b_dtype is not None and grad_b.dtype != ctx.b_dtype:
                grad_b = grad_b.to(ctx.b_dtype)
        return grad_x, grad_w, grad_b, None, None, None


def wrap_cached_linear(linear: nn.Linear, tag: str) -> None:
    """Install the checkpoint-owned linear output cache hook on ``linear``, once."""
    if getattr(linear, "_h3_linear_cache_wrapped", False):
        return
    if getattr(linear, "_h3_frozen_nvfp4", False):
        linear._h3_linear_cache_tag = tag
        linear._h3_linear_cache_wrapped = True
        return
    base_forward = linear.forward

    @torch.compiler.disable
    def forward(module: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        cache = _active_linear_cache.get()
        use_tma_dw = bool(getattr(module, "_h3_bf16_tma_dw", False))
        if cache is None or tag not in cache.tags:
            if use_tma_dw and torch.is_grad_enabled() and module.weight.requires_grad:
                from musubi_tuner.minimax_h3.tma_qkv_dw import _Bf16TmaDwLinear

                return _Bf16TmaDwLinear.apply(x, module.weight, module.bias)
            return base_forward(x)
        return _CachedLinear.apply(x, module.weight, module.bias, cache, tag, use_tma_dw)

    linear.forward = types.MethodType(forward, linear)
    linear._h3_linear_cache_wrapped = True
