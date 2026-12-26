"""Reusable checkpoint-activation offload for MiniMax H3."""

from __future__ import annotations

import threading
import weakref
from contextlib import contextmanager
from dataclasses import dataclass

import torch

OFFLOAD_DTYPES = ("none", "fp8_e4m3")
OFFLOAD_GROWTH_MIB = (0, 4, 8)

# Below this payload size a tensor contributes nothing measurable to PCIe
# traffic or pinned residency, so it is never worth trading accuracy for.
# Normalization statistics and other small per-block saves stay bit-exact.
COMPRESSION_MIN_BYTES = 1 << 20

# Mirrors the scale convention of ``modules/fp8_optimization_utils``:
# ``scale = amax / finfo(fp8).max``, clamped away from zero, quantized value is
# ``clamp(x / scale)`` and the dequantized value is ``q * scale``.
_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = 448.0
_SCALE_MIN = 1e-8
_SCALE_BYTES = 4
# E4M3FN has two NaN encodings and no infinities. Use those bytes for
# signed infinities and reserve negative zero for NaN (canonicalize zeros).
_POS_INF = 0x7F
_NEG_INF = 0xFF
_NAN = 0x80


def _fp8_payload_layout(numel: int) -> tuple[int, int]:
    """Return ``(scale_offset, total_bytes)`` for a packed fp8 payload.

    The scale is carried in the same buffer as the payload so a single copy
    moves both. Its offset is rounded up to four bytes because ``Tensor.view``
    to ``float32`` requires a four-byte-aligned storage offset.
    """
    scale_offset = (numel + _SCALE_BYTES - 1) // _SCALE_BYTES * _SCALE_BYTES
    return scale_offset, scale_offset + _SCALE_BYTES


def _pinned_capacity(numel: int, required: int, element_size: int = 1, growth_mib: int = 0) -> int:
    """Size the pooled pinned buffer for an activation of ``numel`` elements.

    Power-of-two growth avoids repeatedly leaving differently sized allocations
    in PyTorch's pinned-memory allocator while bounding retained capacity to
    less than 2x the largest input. The fp8 scale slot is added on top of that
    power of two rather than folded into it: activation payloads sit on or just
    under a power of two, and rounding four extra bytes up would double the very
    allocation this compression exists to halve.
    """
    geometric = max(1 << max(numel - 1, 0).bit_length(), numel) + max(required - numel, 0)
    if not growth_mib:
        return geometric
    quantum = growth_mib * (1 << 20)
    rounded_bytes = ((required * element_size + quantum - 1) // quantum) * quantum
    rounded_elements = (rounded_bytes + element_size - 1) // element_size
    # Keep small saves at their existing smaller capacities.
    return min(geometric, rounded_elements)


@dataclass(eq=False)
class _PinnedBuffer:
    storage: torch.Tensor
    owner: weakref.ReferenceType[_OffloadedTensor] | None = None
    last_read: torch.cuda.Event | None = None
    reserved: bool = False
    last_used_seq: int = 0


@dataclass
class _OffloadedTensor:
    block_index: int
    ordinal: int
    cpu: torch.Tensor
    device: torch.device
    d2h_event: torch.cuda.Event
    gpu: torch.Tensor | None = None
    h2d_event: torch.cuda.Event | None = None
    consumed: bool = False
    # Set only for fp8-compressed payloads; ``cpu`` is then a flat uint8 view
    # holding the fp8 bytes followed by the float32 per-tensor scale.
    compressed: bool = False
    shape: torch.Size | None = None
    dtype: torch.dtype | None = None
    numel: int = 0
    invocation: tuple[int, int] = (0, 0)
    slot: _PinnedBuffer | None = None


class ReusableActivationOffloader:
    """Reuse pinned checkpoint-input buffers and prefetch reverse-order inputs."""

    def __init__(
        self,
        offload_dtype: str = "none",
        growth_mib: int = 0,
        max_pinned_bytes: int | None = None,
        over_budget_policy: str = "pageable",
    ) -> None:
        if max_pinned_bytes is not None and (type(max_pinned_bytes) is not int or max_pinned_bytes <= 0):
            raise ValueError("max_pinned_bytes must be a positive integer")
        if over_budget_policy not in ("pageable", "error"):
            raise ValueError("over_budget_policy must be 'pageable' or 'error'")
        self._max_pinned_bytes = max_pinned_bytes
        self._over_budget_policy = over_budget_policy
        self._use_seq = 0
        self._current_pinned_bytes = 0
        self.peak_pinned_bytes = 0
        self.evictions = 0
        self.oversized_fallbacks = 0
        if type(growth_mib) is not int or growth_mib not in OFFLOAD_GROWTH_MIB:
            raise ValueError(f"unsupported activation offload growth {growth_mib!r}; expected one of {OFFLOAD_GROWTH_MIB}")
        if not torch.cuda.is_available():
            raise RuntimeError("reusable H3 activation offload requires CUDA")
        # Keep one geometrically grown allocation per concurrent save at a position.
        # Keying the pool by the exact shape retains a complete set of buffers
        # for every sequence length encountered by a multi-bucket dataset.  A
        # real H3 buffer is large enough that this can exhaust pinned host RAM
        # after only a handful of distinct buckets (and once per DDP process).
        self._pool: dict[tuple[int, int, torch.dtype, bool], list[_PinnedBuffer]] = {}
        self._lock = threading.Lock()
        self._handles: weakref.WeakValueDictionary[tuple[tuple[int, int], int, int], _OffloadedTensor] = (
            weakref.WeakValueDictionary()
        )
        self._forward_id = 0
        self._block_calls: dict[int, int] = {}
        self._offload_dtype = "none"
        self._growth_mib = growth_mib
        self.set_offload_dtype(offload_dtype)
        self._stream = torch.cuda.Stream()
        # A dedicated D2H stream keeps the save-side copy off the compute stream,
        # so offloading a block's activations overlaps the next block's forward
        # instead of serializing with it. It stays separate from the H2D stream:
        # the two directions are only ever active in different phases (D2H during
        # forward, H2D prefetch during backward), but a shared stream would still
        # order a cold-start ``_schedule`` behind whatever D2H work was queued.
        self._d2h_stream = torch.cuda.Stream()

    def set_offload_dtype(self, offload_dtype: str) -> None:
        """Select the wire dtype of the CPU-resident copy.

        ``none`` keeps today's behaviour: the activation is stored in its own
        dtype and the recomputation sees a bit-exact copy. ``fp8_e4m3`` casts
        large floating payloads to ``torch.float8_e4m3fn`` on the GPU before the
        D2H copy, halving both PCIe traffic and pinned residency for bf16/fp16
        activations at the cost of a slightly lossy recomputation.
        """
        if offload_dtype not in OFFLOAD_DTYPES:
            raise ValueError(f"unsupported activation offload dtype {offload_dtype!r}; expected one of {OFFLOAD_DTYPES}")
        if offload_dtype != "none" and not hasattr(torch, "float8_e4m3fn"):
            raise RuntimeError("fp8 checkpoint-activation offload requires a PyTorch build with torch.float8_e4m3fn")
        with self._lock:
            self._offload_dtype = offload_dtype
            self._pool.clear()
            self._current_pinned_bytes = 0

    @staticmethod
    def _read_complete(slot: _PinnedBuffer) -> bool:
        if slot.last_read is None:
            return True
        query = getattr(slot.last_read, "query", None)
        return query is not None and query()

    def _evict_idle(self, current: _PinnedBuffer | None, target: int) -> None:
        candidates = sorted(
            (slot.last_used_seq, key, slot)
            for key, slots in self._pool.items()
            for slot in slots
            if slot is not current and not slot.reserved and (slot.owner is None or slot.owner() is None)
        )
        for _, key, slot in candidates:
            if not self._read_complete(slot):
                continue
            slots = self._pool[key]
            slots.remove(slot)
            if not slots:
                del self._pool[key]
            self._current_pinned_bytes -= slot.storage.nbytes
            self.evictions += 1
            if self._current_pinned_bytes <= target:
                break

    def _acquire(self, key, numel, required, dtype, element_size) -> _PinnedBuffer:
        with self._lock:
            slot = next(
                (
                    s
                    for s in self._pool.get(key, ())
                    if not s.reserved
                    and (s.owner is None or s.owner() is None)
                    and (s.storage.numel() >= required or self._read_complete(s))
                ),
                None,
            )
            if slot is None or slot.storage.numel() < required:
                capacity = _pinned_capacity(numel, required, element_size, self._growth_mib)
                requested = capacity * element_size
                delta = requested - (slot.storage.nbytes if slot is not None else 0)
                limit = self._max_pinned_bytes
                if limit is not None and self._current_pinned_bytes + delta > limit:
                    if requested <= limit:
                        evictable = sum(
                            s.storage.nbytes
                            for slots in self._pool.values()
                            for s in slots
                            if s is not slot
                            and not s.reserved
                            and (s.owner is None or s.owner() is None)
                            and self._read_complete(s)
                        )
                        if self._current_pinned_bytes + delta - evictable <= limit:
                            self._evict_idle(slot, limit - delta)
                    if self._current_pinned_bytes + delta > limit:
                        if self._over_budget_policy == "error":
                            raise RuntimeError(
                                f"Activation offload requested {requested} bytes, "
                                f"current_pinned_bytes={self._current_pinned_bytes}, max_pinned_bytes={limit}"
                            )
                        storage = torch.empty(required, dtype=dtype, device="cpu", pin_memory=False)
                        self.oversized_fallbacks += 1
                        return _PinnedBuffer(storage, reserved=True)
                if slot is not None and limit is not None:
                    # Release the old capacity before asking the allocator for its replacement.
                    previous = slot.storage.nbytes
                    slot.storage = torch.empty(0, dtype=dtype, device="cpu")
                    self._current_pinned_bytes -= previous
                    delta = requested
                storage = torch.empty(capacity, dtype=dtype, device="cpu", pin_memory=True)
                if slot is None:
                    slot = _PinnedBuffer(storage)
                    self._pool.setdefault(key, []).append(slot)
                else:
                    slot.storage = storage
                self._current_pinned_bytes += delta
                self.peak_pinned_bytes = max(self.peak_pinned_bytes, self._current_pinned_bytes)
            self._use_seq += 1
            slot.last_used_seq = self._use_seq
            slot.reserved = True
            return slot

    def _should_compress(self, tensor: torch.Tensor) -> bool:
        if self._offload_dtype != "fp8_e4m3":
            return False
        # Integer and boolean saves (index tensors, masks) carry no scale and
        # must survive exactly; anything already at or below one byte per
        # element has nothing left to compress.
        if tensor.dtype not in (torch.bfloat16, torch.float16):
            # fp32 activations are reachable (an fp32 model, or a test harness),
            # and squashing 24 mantissa bits to 3 is not a trade this flag
            # promises, so they pass through in their own dtype.
            return False
        return tensor.numel() * tensor.element_size() >= COMPRESSION_MIN_BYTES

    def begin_forward(self) -> None:
        """Start a new prefetch sequence without retiring earlier graphs."""
        self._forward_id += 1
        self._block_calls.clear()

    def reset(self) -> None:
        """Drop speculative copies after errors. Live saves can still replay."""
        for handle in list(self._handles.values()):
            handle.gpu = None
            handle.h2d_event = None
        self._handles.clear()
        self.begin_forward()

    @contextmanager
    def context(self, block_index: int):
        # Fused arms visit each block in the same order. Only prefetch within
        # that visit and forward, even if backward interleaves multiple graphs.
        visit = self._block_calls.get(block_index, 0)
        self._block_calls[block_index] = visit + 1
        invocation = (self._forward_id, visit)
        ordinal = 0

        def pack(tensor: torch.Tensor):
            nonlocal ordinal
            if tensor.device.type != self._d2h_stream.device.type or tensor.numel() == 0:
                return tensor
            current_ordinal = ordinal
            ordinal += 1
            compressed = self._should_compress(tensor)
            key = (block_index, current_ordinal, tensor.dtype, compressed)
            # Only autograd owns a save. Even after unpack, retain_graph=True
            # may request it again. Dropping an unused graph also frees its slot.
            if compressed:
                # One byte per element plus the four-byte per-tensor scale.
                _, required = _fp8_payload_layout(tensor.numel())
                storage_dtype = torch.uint8
            else:
                required = tensor.numel()
                storage_dtype = tensor.dtype
            slot = self._acquire(key, tensor.numel(), required, storage_dtype, 1 if compressed else tensor.element_size())
            try:
                storage = slot.storage
                cpu = storage[:required] if compressed else storage[:required].view(tensor.shape)
                compute_stream = torch.cuda.current_stream(tensor.device)
                # The side stream may not read the activation before compute has
                # produced it.
                produced = torch.cuda.Event()
                produced.record(compute_stream)
                event = torch.cuda.Event()
                with torch.cuda.stream(self._d2h_stream):
                    self._d2h_stream.wait_event(produced)
                    # Graph disposal can precede completion of a speculative H2D.
                    # Prior writes already share this D2H stream.
                    if slot.last_read is not None:
                        self._d2h_stream.wait_event(slot.last_read)
                        slot.last_read = None
                    # Quantizing here rather than before ``produced`` keeps the cast
                    # off the compute stream -- the whole point of the dedicated D2H
                    # stream is that offloading a block overlaps the next block's
                    # forward -- and the wait above already orders it after the
                    # producer, so it cannot read a half-written activation.
                    payload = self._quantize(tensor) if compressed else tensor
                    cpu.copy_(payload, non_blocking=True)
                    event.record(self._d2h_stream)
                # The GPU activation is now read by a stream other than the one that
                # allocated it; without this the caching allocator may hand its
                # memory to a later compute-stream allocation while the copy is in
                # flight. Same hand-off the H2D side registers in _materialize.
                tensor.record_stream(self._d2h_stream)
                handle = _OffloadedTensor(
                    block_index,
                    current_ordinal,
                    cpu,
                    tensor.device,
                    event,
                    compressed=compressed,
                    shape=tensor.shape,
                    dtype=tensor.dtype,
                    numel=tensor.numel(),
                    invocation=invocation,
                    slot=slot,
                )
                with self._lock:
                    slot.owner = weakref.ref(handle)
                    slot.reserved = False
            except BaseException:
                with self._lock:
                    slot.reserved = False
                raise
            self._handles[(invocation, block_index, current_ordinal)] = handle
            return handle

        def unpack(value):
            if not isinstance(value, _OffloadedTensor):
                return value
            result = self._materialize(value)
            value.consumed = True
            self._prefetch_previous(value)
            return result

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            yield

    @staticmethod
    def _quantize(tensor: torch.Tensor) -> torch.Tensor:
        """Pack ``tensor`` into a flat uint8 buffer of fp8 bytes plus its scale.

        Round-to-nearest-even is the only rounding involved, so the packed bytes
        are a deterministic function of the input.
        """
        numel = tensor.numel()
        scale_offset, total = _fp8_payload_layout(numel)
        buffer = torch.empty(total, dtype=torch.uint8, device=tensor.device)
        payload = buffer[:numel].view(_FP8_DTYPE).view(tensor.shape)
        scale_slot = buffer[scale_offset : scale_offset + _SCALE_BYTES].view(torch.float32)

        values = tensor.detach()
        amax = values.abs().nan_to_num_(posinf=0.0).amax().float()
        scale = torch.where(amax == 0, 1.0, (amax / _FP8_MAX).clamp_min(_SCALE_MIN))
        scale_slot.copy_(scale)
        payload.copy_(values.float().div_(scale).clamp_(-_FP8_MAX, _FP8_MAX))
        # Keep the one-byte wire format and do all special-value handling on
        # the copy stream, without inspecting a device scalar on the host.
        codes = payload.view(torch.uint8)
        codes.masked_fill_(codes == _NAN, 0)
        codes.masked_fill_(values.isnan(), _NAN)
        codes.masked_fill_(values.isposinf(), _POS_INF)
        codes.masked_fill_(values.isneginf(), _NEG_INF)
        return buffer

    @staticmethod
    def _dequantize(buffer: torch.Tensor, handle: _OffloadedTensor) -> torch.Tensor:
        assert handle.shape is not None and handle.dtype is not None
        scale_offset, _ = _fp8_payload_layout(handle.numel)
        payload = buffer[: handle.numel].view(_FP8_DTYPE).view(handle.shape)
        scale = buffer[scale_offset : scale_offset + _SCALE_BYTES].view(torch.float32)
        limit = torch.finfo(handle.dtype).max
        result = payload.float().mul_(scale).clamp_(-limit, limit).to(handle.dtype)
        codes = payload.view(torch.uint8)
        result.masked_fill_(codes == _NAN, float("nan"))
        result.masked_fill_(codes == _POS_INF, float("inf"))
        result.masked_fill_(codes == _NEG_INF, -float("inf"))
        return result

    def _prefetch_previous(self, handle: _OffloadedTensor) -> None:
        next_handle = self._handles.get((handle.invocation, handle.block_index - 1, handle.ordinal))
        if next_handle is not None and not next_handle.consumed and next_handle.gpu is None:
            self._schedule(next_handle)

    def _schedule(self, handle: _OffloadedTensor) -> None:
        with torch.cuda.stream(self._stream):
            self._stream.wait_event(handle.d2h_event)
            # Allocation and the asynchronous writer share one stream.  The
            # consumer is registered in _materialize after it waits for this
            # copy, giving the caching allocator both sides of the hand-off.
            staged = torch.empty(handle.cpu.shape, dtype=handle.cpu.dtype, device=handle.device)
            staged.copy_(handle.cpu, non_blocking=True)
            assert handle.slot is not None
            # Dequantization stays on the prefetch stream: it is ordered after
            # the copy it consumes, and the compute stream waits on the event
            # below. Protect the pinned source even if dequantization fails.
            try:
                handle.gpu = self._dequantize(staged, handle) if handle.compressed else staged
            finally:
                handle.h2d_event = self._stream.record_event()
                handle.slot.last_read = handle.h2d_event

    def _materialize(self, handle: _OffloadedTensor) -> torch.Tensor:
        if handle.gpu is None:
            self._schedule(handle)
        assert handle.gpu is not None and handle.h2d_event is not None
        compute_stream = torch.cuda.current_stream(handle.device)
        compute_stream.wait_event(handle.h2d_event)
        result = handle.gpu
        result.record_stream(compute_stream)
        handle.gpu = None
        handle.h2d_event = None
        return result

    @property
    def offload_dtype(self) -> str:
        return self._offload_dtype

    @property
    def pooled_bytes(self) -> int:
        return self._current_pinned_bytes

    @property
    def current_pinned_bytes(self) -> int:
        return self._current_pinned_bytes

    def pool_stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "current_pinned_bytes": self._current_pinned_bytes,
                "peak_pinned_bytes": self.peak_pinned_bytes,
                "evictions": self.evictions,
                "oversized_fallbacks": self.oversized_fallbacks,
            }
