"""Three-slot trainable ring with displaced prefetch and separate copy streams."""

from __future__ import annotations

import torch

from musubi_tuner.modules.custom_offloading_utils import (
    TrainableBlockRingOffloader,
    _clean_memory_on_device,
)


class DisplacedRing(TrainableBlockRingOffloader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.B != 3:
            raise ValueError("--h3_split_trainable_ring requires exactly three effective slots")
        self.load_stream = self.copy_stream
        self.writeback_stream = torch.cuda.Stream(device=self.device)
        self._reset_events()

    def _reset_events(self):
        self.slot_load_event = [None] * self.B
        self.slot_writeback_event = [None] * self.B
        self.master_read_event = {}
        self.master_writeback_event = {}

    def _evict(self, slot, *, writeback, retain_owner=False):
        block_idx = self.in_slot[slot]
        if block_idx is None:
            return
        if writeback:
            with torch.cuda.stream(self.writeback_stream):
                for event in (self.slot_load_event[slot], self.free_event[slot], self.master_read_event.get(block_idx)):
                    if event is not None:
                        self.writeback_stream.wait_event(event)
                self.cpu_flat[block_idx].copy_(self.ring_flat[slot], non_blocking=True)
                event = torch.cuda.Event()
                event.record(self.writeback_stream)
            self.slot_writeback_event[slot] = event
            self.master_writeback_event[block_idx] = event
            if retain_owner:
                self.load_event[block_idx] = event
        if retain_owner:
            return
        self._bind(block_idx, self.cpu_flat[block_idx])
        self.in_slot[slot] = None
        self.load_event.pop(block_idx, None)

    def _load(self, rank, slot, *, writeback_owner=False):
        block_idx = self.stream_idx[rank]
        if self.in_slot[slot] == block_idx:
            self._bind(block_idx, self.ring_flat[slot])
            return
        self._evict(slot, writeback=writeback_owner)
        with torch.cuda.stream(self.load_stream):
            for event in (
                self.free_event[slot],
                self.slot_writeback_event[slot],
                self.master_writeback_event.get(block_idx),
            ):
                if event is not None:
                    self.load_stream.wait_event(event)
            self.ring_flat[slot].copy_(self.cpu_flat[block_idx], non_blocking=True)
            event = torch.cuda.Event()
            event.record(self.load_stream)
        self.free_event[slot] = None
        self.slot_load_event[slot] = event
        self.master_read_event[block_idx] = event
        self._bind(block_idx, self.ring_flat[slot])
        self.in_slot[slot] = block_idx
        self.load_event[block_idx] = event

    def _finish_backward_rank(self, rank):
        slot = rank % self.B
        if self.in_slot[slot] != self.stream_idx[rank]:
            raise RuntimeError(f"unexpected backward owner at rank {rank}: {self.in_slot}")
        self.free_event[slot] = torch.cuda.current_stream(self.device).record_event()
        self._evict(slot, writeback=True, retain_owner=rank < self.B)
        if rank >= 2:
            target = rank - 2
            target_slot = target % self.B
            owner = self.in_slot[target_slot]
            if owner not in (None, self.stream_idx[target]):
                raise RuntimeError(f"unexpected prefetch owner at rank {rank}: {self.in_slot}")
            self._load(target, target_slot)

    def synchronize(self):
        self.load_stream.synchronize()
        if self.writeback_stream is not self.load_stream:
            self.writeback_stream.synchronize()

    def prepare_block_devices_before_forward(self, blocks):
        self.synchronize()
        if not self._prepared:
            self._reset_events()
        return super().prepare_block_devices_before_forward(blocks)

    def set_forward_only(self, forward_only):
        self.synchronize()
        if forward_only and self._phase == "backward" and self._last_wait_rank == 0:
            self._finish_backward_rank(0)
            self.synchronize()
        self.forward_only = forward_only
        self._phase = "forward"
        self._last_wait_rank = None

    def checkpoint_to_cpu(self):
        torch.cuda.synchronize(self.device)
        self.synchronize()
        owners = list(self.in_slot)
        for slot in range(self.B):
            self._evict(slot, writeback=True)
        self.synchronize()
        return owners

    def checkpoint_restore_devices(self, owners=None):
        if owners is None:
            owners = [self.stream_idx[rank] for rank in range(self.B)]
            self._phase = "forward"
            self._last_wait_rank = None
        for slot, block_idx in enumerate(owners):
            if block_idx is not None:
                self._load(self.rank[block_idx], slot)
        self.synchronize()
        torch.cuda.current_stream(self.device).wait_stream(self.load_stream)

    def offload_to_cpu(self, blocks):
        if self._promoted_flats:
            self.set_trainable_residency(self.blocks_to_swap + len(self._promoted_flats))
        torch.cuda.synchronize(self.device)
        self.synchronize()
        for slot in range(self.B):
            self._evict(slot, writeback=True)
        self.synchronize()
        for block in blocks:
            block.to("cpu")
        self.ring_flat.clear()
        self.load_event.clear()
        self._reset_events()
        self._reuse_offloaded_masters = self.pin_pool_blocks > 1 and (self._prepared or self._reuse_offloaded_masters)
        self._prepared = False
        self._phase = "forward"
        self._last_wait_rank = None
        _clean_memory_on_device(self.device)
