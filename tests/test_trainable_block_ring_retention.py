"""CPU scheduling regressions; actual CUDA transfers are checked separately."""

from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from musubi_tuner.modules.custom_offloading_utils import TrainableBlockRingOffloader


class _Event:
    def __init__(self, log):
        self.log = log

    def record(self, stream):
        self.log.append(("record", stream.name, self))


class _Stream:
    def __init__(self, name, log):
        self.name = name
        self.log = log

    def record_event(self):
        event = _Event(self.log)
        event.record(self)
        return event

    def wait_event(self, event):
        self.log.append(("wait", self.name, event))

    def wait_stream(self, stream):
        self.log.append(("wait_stream", self.name, stream))

    def synchronize(self):
        self.log.append(("synchronize", self.name))


@pytest.fixture
def cuda_schedule(monkeypatch):
    log = []
    copy_stream = _Stream("copy", log)
    compute_stream = _Stream("compute", log)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", lambda: _Event(log))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: compute_stream)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    return log, copy_stream


def _ring(copy_stream, ring_size, owners):
    blocks = [nn.Linear(2, 2) for _ in range(ring_size + 2)]
    ring = TrainableBlockRingOffloader.__new__(TrainableBlockRingOffloader)
    ring.B = ring_size
    ring.S = len(blocks)
    ring.stream_idx = list(range(ring.S))
    ring.rank = {index: index for index in ring.stream_idx}
    ring.device = torch.device("cpu")
    ring.copy_stream = copy_stream
    ring._phase = "forward"
    ring._last_wait_rank = None
    ring.forward_only = False
    ring._entries = {}
    ring.cpu_flat = {}
    for index, block in enumerate(blocks):
        entries = ring._block_tensors(block)
        ring._layout, size = ring._make_layout([entry[3] for entry in entries])
        flat = torch.zeros(size, dtype=torch.uint8)
        for entry, view in zip(entries, ring._views(flat)):
            view.copy_(entry[3])
        ring._entries[index] = [(module, name, parameter) for module, name, parameter, _ in entries]
        ring.cpu_flat[index] = flat
        ring._bind(index, flat)
    ring.in_slot = list(owners)
    ring.ring_flat = [ring.cpu_flat[owner].clone() for owner in owners]
    ring.free_event = [None] * ring_size
    ring.load_event = {}
    for slot, owner in enumerate(owners):
        ring._bind(owner, ring.ring_flat[slot])
    return ring, blocks


@pytest.mark.parametrize("ring_size,rank", [(1, 0), (2, 0), (2, 1)])
def test_finish_retains_updated_owner_and_fences_next_use(cuda_schedule, ring_size, rank):
    log, copy_stream = cuda_schedule
    ring, blocks = _ring(copy_stream, ring_size, range(ring_size))
    with torch.no_grad():
        blocks[rank].weight.add_(7)
    pointer = blocks[rank].weight.data_ptr()
    parameter_ids = [id(parameter) for parameter in blocks[rank].parameters()]

    with patch.object(ring, "_bind", wraps=ring._bind) as bind:
        ring._finish_backward_rank(rank)
        bind.assert_not_called()

    assert ring.in_slot[rank] == rank
    assert [id(parameter) for parameter in blocks[rank].parameters()] == parameter_ids
    assert blocks[rank].weight.data_ptr() == pointer
    assert torch.equal(ring.cpu_flat[rank], ring.ring_flat[rank])
    compute_done = ring.free_event[rank]
    writeback_done = ring.load_event[rank]
    assert log == [
        ("record", "compute", compute_done),
        ("wait", "copy", compute_done),
        ("record", "copy", writeback_done),
    ]
    ring.wait_for_block(rank)
    assert log[-1] == ("wait", "compute", writeback_done)
    assert ring.load_event[rank] is writeback_done
    assert ring.in_slot[rank] == rank
    assert blocks[rank].weight.data_ptr() == pointer


def test_finish_unexpected_owner_preserves_old_writeback_and_reload(cuda_schedule):
    log, copy_stream = cuda_schedule
    ring, blocks = _ring(copy_stream, 1, [1])
    with torch.no_grad():
        blocks[1].weight.add_(3)
    updated_owner = ring.ring_flat[0].clone()

    ring._finish_backward_rank(0)

    assert torch.equal(ring.cpu_flat[1], updated_owner)
    assert ring.in_slot == [0]
    assert blocks[1].weight.data_ptr() == ring._views(ring.cpu_flat[1])[0].data_ptr()
    assert blocks[0].weight.data_ptr() == ring._views(ring.ring_flat[0])[0].data_ptr()
    assert torch.equal(ring.ring_flat[0], ring.cpu_flat[0])
    assert log[0][:2] == ("record", "compute")
    assert log[1] == ("wait", "copy", log[0][2])
    assert 0 in ring.load_event


def test_checkpoint_retires_retained_owner_and_reloads_modified_master(cuda_schedule):
    _, copy_stream = cuda_schedule
    ring, blocks = _ring(copy_stream, 2, [0, 1])
    with torch.no_grad():
        blocks[0].weight.add_(4)
    ring._finish_backward_rank(0)

    owners = ring.checkpoint_to_cpu()
    assert owners == [0, 1]
    assert ring.in_slot == [None, None]
    assert ring.load_event == {}
    assert blocks[0].weight.data_ptr() == ring._views(ring.cpu_flat[0])[0].data_ptr()
    with torch.no_grad():
        blocks[0].weight.fill_(42)

    ring.checkpoint_restore_devices(owners)
    assert ring.in_slot == owners
    assert blocks[0].weight.data_ptr() == ring._views(ring.ring_flat[0])[0].data_ptr()
    assert torch.equal(blocks[0].weight, torch.full_like(blocks[0].weight, 42))
    assert torch.equal(ring.ring_flat[0], ring.cpu_flat[0])


def test_switch_to_forward_only_finishes_pending_rank_zero(cuda_schedule):
    _, copy_stream = cuda_schedule
    ring, blocks = _ring(copy_stream, 1, [0])
    ring._phase = "backward"
    ring._last_wait_rank = 0
    with torch.no_grad():
        blocks[0].weight.add_(2)

    ring.set_forward_only(True)

    assert ring.forward_only
    assert ring._phase == "forward"
    assert ring._last_wait_rank is None
    assert ring.in_slot == [0]
    assert torch.equal(ring.cpu_flat[0], ring.ring_flat[0])
