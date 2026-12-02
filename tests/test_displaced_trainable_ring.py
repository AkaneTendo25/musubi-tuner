"""CPU scheduling regressions for the split-stream trainable ring."""

from contextlib import nullcontext
from itertools import count

import torch
import torch.nn as nn

from musubi_tuner.modules.displaced_trainable_ring import DisplacedRing


class _Event:
    def __init__(self, log, name):
        self.log = log
        self.name = name

    def record(self, stream):
        self.log.append(("record", stream.name, self.name))


class _Stream:
    def __init__(self, name, log, event_factory):
        self.name = name
        self.log = log
        self.event_factory = event_factory

    def record_event(self):
        event = self.event_factory()
        event.record(self)
        return event

    def wait_event(self, event):
        self.log.append(("wait", self.name, event.name))

    def wait_stream(self, stream):
        self.log.append(("wait_stream", self.name, stream.name))

    def synchronize(self):
        self.log.append(("synchronize", self.name))


def _displaced_ring(monkeypatch):
    log = []
    event_ids = count()

    def event_factory():
        return _Event(log, f"event-{next(event_ids)}")

    compute_stream = _Stream("compute", log, event_factory)
    load_stream = _Stream("load", log, event_factory)
    writeback_stream = _Stream("writeback", log, event_factory)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", event_factory)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_args: compute_stream)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_args: None)

    blocks = [nn.Linear(2, 2) for _ in range(6)]
    ring = DisplacedRing.__new__(DisplacedRing)
    ring.B = 3
    ring.S = 5
    ring.stream_idx = [1, 2, 3, 4, 5]
    ring.rank = {block_idx: rank for rank, block_idx in enumerate(ring.stream_idx)}
    ring.device = torch.device("cpu")
    ring.copy_stream = load_stream
    ring.load_stream = load_stream
    ring.writeback_stream = writeback_stream
    ring._phase = "forward"
    ring._last_wait_rank = None
    ring.forward_only = False
    ring._entries = {}
    ring.cpu_flat = {}
    ring._layout = None
    for block_idx in ring.stream_idx:
        entries = ring._block_tensors(blocks[block_idx])
        layout, size = ring._make_layout([entry[3] for entry in entries])
        if ring._layout is None:
            ring._layout = layout
        flat = torch.zeros(size, dtype=torch.uint8)
        for entry, view in zip(entries, ring._views(flat)):
            view.copy_(entry[3])
        ring._entries[block_idx] = [(module, name, parameter) for module, name, parameter, _ in entries]
        ring.cpu_flat[block_idx] = flat
        ring._bind(block_idx, flat)

    ring.ring_flat = [ring.cpu_flat[block_idx].clone() for block_idx in ring.stream_idx[: ring.B]]
    ring.in_slot = list(ring.stream_idx[: ring.B])
    ring.free_event = [None] * ring.B
    ring.load_event = {}
    ring.slot_load_event = [None] * ring.B
    ring.slot_writeback_event = [None] * ring.B
    ring.master_read_event = {}
    ring.master_writeback_event = {}
    for slot, block_idx in enumerate(ring.in_slot):
        event = _Event(log, f"initial-load-{block_idx}")
        ring.slot_load_event[slot] = event
        ring.load_event[block_idx] = event
        ring.master_read_event[block_idx] = event
        ring._bind(block_idx, ring.ring_flat[slot])

    return ring, blocks, log


def test_displaced_reuse_orders_writeback_before_the_next_load(monkeypatch):
    ring, blocks, log = _displaced_ring(monkeypatch)
    owner = ring.in_slot[0]
    target = ring.stream_idx[3]
    compute_done = _Event(log, "compute-done")
    master_read_done = _Event(log, "master-read-1")
    prior_master_writeback = _Event(log, "prior-master-writeback")
    ring.free_event[0] = compute_done
    ring.master_read_event[owner] = master_read_done
    ring.master_writeback_event[target] = prior_master_writeback
    with torch.no_grad():
        blocks[owner].weight.add_(5)
    updated = blocks[owner].weight.detach().clone()

    ring._load(3, 0, writeback_owner=True)

    writeback_done = ring.slot_writeback_event[0]
    load_done = ring.slot_load_event[0]
    assert log == [
        ("wait", "writeback", "initial-load-1"),
        ("wait", "writeback", compute_done.name),
        ("wait", "writeback", master_read_done.name),
        ("record", "writeback", writeback_done.name),
        ("wait", "load", compute_done.name),
        ("wait", "load", writeback_done.name),
        ("wait", "load", prior_master_writeback.name),
        ("record", "load", load_done.name),
    ]
    assert ring.master_writeback_event[owner] is writeback_done
    assert ring.in_slot[0] == target
    torch.testing.assert_close(ring._views(ring.cpu_flat[owner])[0], updated)
    torch.testing.assert_close(blocks[target].weight, ring._views(ring.cpu_flat[target])[0])


def test_displaced_ring_completes_backward_and_reuses_retained_owners(monkeypatch):
    ring, blocks, log = _displaced_ring(monkeypatch)
    expected_masters = {block_idx: ring._views(ring.cpu_flat[block_idx])[0].clone() + block_idx for block_idx in ring.stream_idx}

    ring.wait_for_block(0)
    for block_idx in ring.stream_idx:
        ring.wait_for_block(block_idx)
        ring.submit_move_blocks_forward(blocks, block_idx)

    for block_idx in (5, 4, 3, 2, 1):
        ring.wait_for_block(block_idx)
        with torch.no_grad():
            blocks[block_idx].weight.add_(block_idx)
    ring.wait_for_block(0)

    assert ring.in_slot == [1, 2, 3]
    assert ring._phase == "forward"
    assert ring._last_wait_rank is None
    assert set(ring.load_event) == {1, 2, 3}
    for block_idx in ring.stream_idx:
        torch.testing.assert_close(ring._views(ring.cpu_flat[block_idx])[0], expected_masters[block_idx])

    # The next forward pass must wait for retained-owner writeback before reading
    # its master, and for the slot writeback before overwriting the ring buffer.
    ring.wait_for_block(0)
    ring.wait_for_block(1)
    start = len(log)
    ring.submit_move_blocks_forward(blocks, 1)

    waits = log[start:]
    compute_free = next(name for action, stream, name in waits if action == "record" and stream == "compute")
    assert ("wait", "load", compute_free) in waits
    assert ("wait", "load", ring.slot_writeback_event[0].name) in waits
    assert ("wait", "load", ring.master_writeback_event[4].name) in waits
    assert ring.in_slot[0] == 4
    assert ring.load_event[4] is ring.slot_load_event[0]
