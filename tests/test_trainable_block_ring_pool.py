"""CPU packing and checkpoint regressions; CUDA transfer behavior is tested separately."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig, TrainableBlockRingOffloader, create_offloader
from musubi_tuner.modules.displaced_trainable_ring import DisplacedRing
from musubi_tuner.training.h3_dense_state import DenseStateHooks, logical_state
from musubi_tuner.utils.safetensors_utils import mem_eff_save_file


class Block(torch.nn.Module):
    def __init__(self, index):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(3, dtype=torch.bfloat16) + index)
        self.bias = torch.nn.Parameter(torch.arange(3, dtype=torch.float32) + index)
        self.register_buffer("tail", torch.tensor([index], dtype=torch.uint8))


class _Stream:
    def synchronize(self):
        pass

    def wait_event(self, event):
        pass

    def wait_stream(self, stream):
        pass

    def record_event(self):
        return SimpleNamespace(record=lambda stream: None)


@pytest.fixture
def cpu_ring(monkeypatch):
    allocations = []
    empty = torch.empty
    stream = _Stream()

    def allocate(*args, **kwargs):
        if kwargs.pop("pin_memory", False):
            allocations.append(args[0])
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda _stream: None))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: stream)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    monkeypatch.setattr("musubi_tuner.modules.custom_offloading_utils._clean_memory_on_device", lambda device: None)

    def build(pool_blocks=1, num_blocks=8, blocks_to_swap=6, ring_size=1, ring_class=TrainableBlockRingOffloader):
        transformer = torch.nn.Module()
        transformer.blocks = torch.nn.ModuleList([Block(i) for i in range(num_blocks)])
        before = {name: value.clone() for name, value in transformer.state_dict().items()}
        ring = ring_class(
            "test",
            transformer.blocks,
            num_blocks,
            blocks_to_swap,
            True,
            torch.device("cuda"),
            ring_size=ring_size,
            pin_pool_blocks=pool_blocks,
        )
        ring.device = torch.device("cpu")
        transformer.offloader = ring
        ring.prepare_block_devices_before_forward(transformer.blocks)
        return transformer, ring, before, allocations

    return build


@pytest.mark.parametrize("ring_class,size", [(TrainableBlockRingOffloader, 2), (DisplacedRing, 3)])
@pytest.mark.parametrize("boundary", ["full", "explicit", "forward", "evict", "tail", "eval", "all_streamed"])
@torch.no_grad()
def test_backward_writeback_once_per_updated_master(cpu_ring, ring_class, size, boundary):
    count = 6 if boundary == "all_streamed" else 7
    model, ring, _, _ = cpu_ring(num_blocks=count, blocks_to_swap=6 - size, ring_size=size, ring_class=ring_class)
    blocks = model.blocks
    assert ring.stream_idx == list(range(count - 6, count))
    # Each master has its own storage. A real copy_ increments its version even
    # if an accidental second writeback would leave the values unchanged.
    versions = [flat._version for flat in ring.cpu_flat.values()]

    def forward():
        if boundary == "all_streamed":
            from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer

            model.blocks_to_swap = ring.blocks_to_swap
            MiniMaxH3Transformer._begin_backward_arms(model)
        for index in range(len(blocks)):
            ring.wait_for_block(index)
            ring.wait_for_block(index)  # initial call through the checkpoint closure
            ring.submit_move_blocks_forward(blocks, index)

    forward()
    stop = {"full": 0, "tail": 5, "all_streamed": 1}.get(boundary, size)
    for rank in range(5, stop - 1, -1):
        index = ring.stream_idx[rank]
        ring.wait_for_block(index)
        blocks[index].weight.add_(100)

    if boundary == "full":
        ring.wait_for_block(0)  # reverse traversal reached the resident prefix
    if boundary in ("explicit", "full", "tail"):
        ring.finish_truncated_backward(blocks)
        ring.finish_truncated_backward(blocks)
    elif boundary == "evict":
        ring._load(0, 0, writeback_owner=False)
    elif boundary == "eval":
        ring.set_forward_only(True)
    forward()

    masters = list(ring.cpu_flat.values())
    assert [ring._views(flat)[0][0].item() for flat in masters] == [
        index + (100 if rank >= stop else 0) for rank, index in enumerate(ring.stream_idx)
    ]
    assert [flat._version - old for flat, old in zip(masters, versions)] == [0] * stop + [1] * (6 - stop)


@pytest.mark.parametrize("ring_class,size", [(TrainableBlockRingOffloader, 2), (DisplacedRing, 3)])
@pytest.mark.parametrize("replay_rank", [0, 2])
@torch.no_grad()
def test_single_nonterminal_replay_flushes_update_without_spurious_forward_writeback(cpu_ring, ring_class, size, replay_rank):
    model, ring, _, _ = cpu_ring(num_blocks=7, blocks_to_swap=6 - size, ring_size=size, ring_class=ring_class)
    blocks = model.blocks
    versions = [flat._version for flat in ring.cpu_flat.values()]

    def forward():
        for index in range(len(blocks)):
            ring.wait_for_block(index)
            ring.wait_for_block(index)
            ring.submit_move_blocks_forward(blocks, index)

    # Back-to-back pure forwards without explicit finish_truncated_backward must not write back.
    forward()
    forward()
    masters = list(ring.cpu_flat.values())
    assert [flat._version - old for flat, old in zip(masters, versions)] == [0] * 6

    # Replaying a single nonterminal rank must write back its update on finish_truncated_backward.
    target_idx = ring.stream_idx[replay_rank]
    ring.wait_for_block(target_idx)
    blocks[target_idx].weight.add_(100)
    ring.finish_truncated_backward(blocks)
    forward()

    assert [ring._views(flat)[0][0].item() for flat in masters] == [
        index + (100 if rank == replay_rank else 0) for rank, index in enumerate(ring.stream_idx)
    ]
    assert [flat._version - old for flat, old in zip(masters, versions)] == [1 if rank == replay_rank else 0 for rank in range(6)]


def _forward(model, ring):
    for index in range(len(model.blocks)):
        ring.wait_for_block(index)
        ring.submit_move_blocks_forward(model.blocks, index)


@pytest.mark.parametrize("ring_class,size", [(TrainableBlockRingOffloader, 2), (DisplacedRing, 3)])
@pytest.mark.parametrize("delta", [1, 4])
@torch.no_grad()
def test_differential_residency_matches_full_refill(cpu_ring, ring_class, size, delta, monkeypatch):
    config = dict(num_blocks=10, ring_size=size, ring_class=ring_class)
    model, ring, _, _ = cpu_ring(**config, blocks_to_swap=5)
    masters = dict(ring.cpu_flat)
    parameter_ids = [id(p) for p in model.parameters()]
    copy = torch.Tensor.copy_
    transfers = []

    def observe(dst, src, **kwargs):
        transfers.append((dst.data_ptr(), src.data_ptr()))
        return copy(dst, src, **kwargs)

    for swap in (5 - delta, 5):
        _forward(model, ring)
        for index in reversed(ring.stream_idx):
            ring.wait_for_block(index)
            model.blocks[index].weight.add_(10)
        ring.finish_truncated_backward()
        for index in ring._promoted_flats:
            model.blocks[index].bias.add_(20)
        expected = {key: value.clone() for key, value in model.state_dict().items()}
        old = dict(zip(ring.in_slot, ring.ring_flat))
        window = list(range(10 - swap - size, 10 - swap))
        overlap = set(old).intersection(window)
        assert len(overlap) == max(0, size - delta)
        transfers.clear()
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "copy_", observe)
            patch.setattr(torch.cuda, "synchronize", lambda *_: pytest.fail("device-wide sync"))
            ring.set_trainable_residency(swap)

        assert ring.in_slot == window
        assert ring._phase == "forward" and ring._last_wait_rank is None
        assert [id(p) for p in model.parameters()] == parameter_ids
        assert len(transfers) == delta
        for index in overlap:
            assert ring.ring_flat[ring.rank[index]] is old[index]
            assert all(old[index].data_ptr() not in pair and masters[index].data_ptr() not in pair for pair in transfers)

        # Compare bindings and master values to a fresh ring refilled from the
        # complete logical state, including the formerly resident prefix.
        reference, fresh, _, _ = cpu_ring(**config, blocks_to_swap=swap)
        fresh.checkpoint_to_cpu()
        reference.load_state_dict(expected)
        fresh.checkpoint_restore_devices()
        assert ring.rank == fresh.rank and ring.in_slot == fresh.in_slot
        ref_state = reference.state_dict()
        assert all(torch.equal(value, ref_state[key]) for key, value in model.state_dict().items())
        for index in ring.stream_idx:
            assert ring.cpu_flat[index] is masters[index]
            for actual, wanted in zip(ring._views(ring.cpu_flat[index]), fresh._views(fresh.cpu_flat[index])):
                assert torch.equal(actual, wanted)


@pytest.mark.parametrize("ring_class,size", [(TrainableBlockRingOffloader, 2), (DisplacedRing, 3)])
@torch.no_grad()
def test_residency_keeps_pending_replay_in_new_window(cpu_ring, ring_class, size):
    model, ring, _, _ = cpu_ring(num_blocks=8, blocks_to_swap=4, ring_size=size, ring_class=ring_class)
    _forward(model, ring)
    index = ring.stream_idx[size]
    ring.wait_for_block(index)
    model.blocks[index].weight.add_(50)
    expected = model.blocks[index].weight.clone()
    slot = ring.ring_flat[0]
    version = ring.cpu_flat[index]._version
    ring.set_trainable_residency(3)
    assert ring.ring_flat[-1] is slot
    assert ring.cpu_flat[index]._version == version + 1
    assert torch.equal(ring._views(ring.cpu_flat[index])[0], expected)
    _forward(model, ring)
    ring.wait_for_block(index)
    assert torch.equal(model.blocks[index].weight, expected)


@pytest.mark.parametrize("ring_class,size", [(TrainableBlockRingOffloader, 2), (DisplacedRing, 3)])
@torch.no_grad()
def test_residency_retry_after_partial_slot_overwrite(cpu_ring, ring_class, size, monkeypatch):
    model, ring, expected, _ = cpu_ring(num_blocks=8, blocks_to_swap=4, ring_size=size, ring_class=ring_class)
    _forward(model, ring)  # tail owners will be recycled for the new window
    copy = torch.Tensor.copy_

    def fail_copy(dst, src, **kwargs):
        copy(dst, src, **kwargs)
        raise RuntimeError("interrupted copy")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "copy_", fail_copy)
        with pytest.raises(RuntimeError, match="interrupted copy"):
            ring.set_trainable_residency(3)

    assert ring.blocks_to_swap == 4
    assert all(torch.equal(value, expected[key]) for key, value in model.state_dict().items())
    ring.set_trainable_residency(3)
    _forward(model, ring)
    assert all(torch.equal(value, expected[key]) for key, value in model.state_dict().items())


@pytest.mark.parametrize("ring_class,size", [(TrainableBlockRingOffloader, 2), (DisplacedRing, 3)])
@torch.no_grad()
def test_accumulation_fences_readers_and_writes_only_updates(cpu_ring, ring_class, size, monkeypatch):
    from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer

    model, ring, _, _ = cpu_ring(num_blocks=7, blocks_to_swap=6 - size, ring_size=size, ring_class=ring_class)
    versions = {i: flat._version for i, flat in ring.cpu_flat.items()}
    trainer = MiniMaxH3Trainer()
    args = SimpleNamespace(block_swap_trainable_ring=True, gradient_accumulation_steps=2)
    network = SimpleNamespace(transformer=model)
    accelerator = SimpleNamespace(unwrap_model=lambda model: model, sync_gradients=False)
    monkeypatch.setattr(MiniMaxH3Trainer.__bases__[0], "process_batch", lambda *args: _forward(model, ring))

    def batch(sync):
        accelerator.sync_gradients = sync
        trainer.process_batch(args, accelerator, model, network, {}, None, None, None, None, None, None, 0)

    batch(False)
    # Give the compute stream distinct events and check that each reused
    # slot waits on its backward reader before the next prefetch.
    events = []
    waits = []

    def record():
        events.append(object())
        return events[-1]

    compute = SimpleNamespace(record_event=record, wait_event=lambda event: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: compute)
    monkeypatch.setattr(ring.copy_stream, "wait_event", waits.append)
    for index in reversed(ring.stream_idx):
        ring.wait_for_block(index)
    assert len(events) == ring.S - 1  # rank zero is still pending
    assert all(event in waits for event in events[: ring.S - size])
    batch(True)  # retires rank zero under the old policy
    assert all(flat._version == versions[i] for i, flat in ring.cpu_flat.items())

    for index in reversed(ring.stream_idx[1:]):
        ring.wait_for_block(index)
        model.blocks[index].weight.add_(100)
    batch(False)  # truncated updating backward
    for rank, index in enumerate(ring.stream_idx):
        flat = ring.cpu_flat[index]
        assert flat._version - versions[index] == int(rank > 0)
        assert torch.equal(ring._views(flat)[0], torch.arange(3, dtype=torch.bfloat16) + index + (100 if rank else 0))


def test_residency_round_trip_keeps_parameters_and_common_masters(cpu_ring):
    model, ring, _, allocations = cpu_ring(pool_blocks=3)
    parameter = model.blocks[1].weight
    pinned_master = ring.cpu_flat[1]
    common = dict(ring.cpu_flat)
    del common[1]
    allocation_count = len(allocations)

    ring.set_trainable_residency(5)
    assert ring.stream_idx == list(range(2, 8))
    assert model.blocks[1].weight is parameter
    assert parameter.untyped_storage().data_ptr() != pinned_master.untyped_storage().data_ptr()
    parameter.data.add_(7)
    expected = parameter.detach().clone()

    ring.offload_to_cpu(model.blocks)
    ring.prepare_block_devices_before_forward(model.blocks)
    assert ring.stream_idx == list(range(1, 8))
    assert ring.cpu_flat[1] is pinned_master
    assert all(ring.cpu_flat[index] is flat for index, flat in common.items())
    assert len(allocations) == allocation_count
    assert model.blocks[1].weight is parameter
    torch.testing.assert_close(parameter, expected, rtol=0, atol=0)


@pytest.mark.parametrize("pool_blocks,group_sizes", [(1, [1] * 7), (3, [3, 3, 1]), (99, [7])])
def test_pooled_masters_are_aligned_disjoint_and_preserve_values(cpu_ring, pool_blocks, group_sizes):
    model, ring, before, allocations = cpu_ring(pool_blocks=pool_blocks)
    assert ring._total_bytes == 513
    stride = 768
    assert allocations == [(count - 1) * stride + ring._total_bytes for count in group_sizes]
    assert all(torch.equal(model.state_dict()[name], value) for name, value in before.items())

    flats = [ring.cpu_flat[index] for index in ring.stream_idx]
    cursor = 0
    for count in group_sizes:
        group = flats[cursor : cursor + count]
        storage = group[0].untyped_storage().data_ptr()
        assert [flat.untyped_storage().data_ptr() for flat in group] == [storage] * count
        assert [flat.storage_offset() for flat in group] == [stride * i for i in range(count)]
        for flat in group:
            for view, (offset, _, dtype, _) in zip(ring._views(flat), ring._layout):
                assert view.data_ptr() == storage + flat.storage_offset() + offset
                assert view.storage_offset() * torch.empty((), dtype=dtype).element_size() == flat.storage_offset() + offset
        cursor += count
    assert len({flat.untyped_storage().data_ptr() for flat in flats}) == len(group_sizes)

    other = flats[1].clone()
    flats[0].fill_(17)
    assert torch.equal(flats[1], other)


def test_h3_size_groups_46_masters_into_four_elevens_and_a_pair(cpu_ring):
    _, ring, _, allocations = cpu_ring(pool_blocks=11, num_blocks=50, blocks_to_swap=44, ring_size=2)
    assert ring.S == 46
    assert allocations == [10 * 768 + 513] * 4 + [768 + 513]


@pytest.mark.parametrize("pool_blocks", [1, 3])
def test_reprepare_keeps_or_rebuilds_masters_without_losing_updates(cpu_ring, pool_blocks):
    model, ring, _, allocations = cpu_ring(pool_blocks=pool_blocks)
    parameter_ids = [id(parameter) for parameter in model.parameters()]
    original_allocations = list(allocations)
    originals = {i: flat.data_ptr() for i, flat in ring.cpu_flat.items()}
    ring.prepare_block_devices_before_forward(model.blocks)
    assert allocations == original_allocations
    assert {i: flat.data_ptr() for i, flat in ring.cpu_flat.items()} == originals

    with torch.no_grad():
        model.blocks[ring.in_slot[0]].weight.add_(13)
    dirty = {name: value.clone() for name, value in model.state_dict().items()}
    ring.offload_to_cpu(model.blocks)
    assert all(torch.equal(model.state_dict()[name], value) for name, value in dirty.items())
    with torch.no_grad():
        for block in model.blocks:
            block.weight.add_(5)
            block.bias.mul_(2)
            block.tail.add_(1)
    updated = {name: value.clone() for name, value in model.state_dict().items()}
    ring.prepare_block_devices_before_forward(model.blocks)
    assert allocations == original_allocations * (1 if pool_blocks > 1 else 2)
    if pool_blocks > 1:
        assert {i: flat.data_ptr() for i, flat in ring.cpu_flat.items()} == originals
    assert [id(parameter) for parameter in model.parameters()] == parameter_ids
    assert all(torch.equal(model.state_dict()[name], value) for name, value in updated.items())


@pytest.mark.parametrize(
    "change",
    ["parameter_data", "buffer", "parameter_identity", "module", "storage_offset", "stride", "neg_view"],
)
def test_changed_binding_rebuilds_pool_and_preserves_current_values(cpu_ring, change):
    model, ring, _, allocations = cpu_ring(pool_blocks=3)
    ring.offload_to_cpu(model.blocks)
    initial_allocations = list(allocations)
    block_index = ring.stream_idx[1]
    block = model.blocks[block_index]
    with torch.no_grad():
        if change == "parameter_data":
            block.weight.data = block.weight.detach().clone().add_(17)
        elif change == "buffer":
            block.tail = block.tail.clone().add_(17)
        elif change == "parameter_identity":
            block.weight = torch.nn.Parameter(block.weight.detach().clone().add_(17))
        elif change == "module":
            model.blocks[block_index] = Block(27)
        elif change == "storage_offset":
            # Same allocation and dtype, but another block's distinct region.
            block.weight.data = ring._views(ring.cpu_flat[ring.stream_idx[2]])[0]
        elif change == "stride":
            flat = ring.cpu_flat[block_index]
            strided = flat[:10].view(torch.bfloat16)[::2]
            strided.copy_(torch.tensor([10, 20, 30], dtype=torch.bfloat16))
            block.weight.data = strided
        else:
            block.bias.data = block.bias.data._neg_view()
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    parameter_ids = [id(parameter) for parameter in model.parameters()]
    ring.prepare_block_devices_before_forward(model.blocks)
    assert allocations == initial_allocations * 2
    assert [id(parameter) for parameter in model.parameters()] == parameter_ids
    assert all(torch.equal(model.state_dict()[name], value) for name, value in expected.items())


def test_reuse_survives_repeated_full_evacuations(cpu_ring):
    model, ring, _, allocations = cpu_ring(pool_blocks=3)
    before = list(allocations)
    original_masters = {i: flat.data_ptr() for i, flat in ring.cpu_flat.items()}
    for _ in range(3):
        with torch.no_grad():
            model.blocks[ring.in_slot[0]].weight.add_(4)
        expected = {name: value.clone() for name, value in model.state_dict().items()}
        ring.offload_to_cpu(model.blocks)
        ring.offload_to_cpu(model.blocks)
        ring.prepare_block_devices_before_forward(model.blocks)
        assert allocations == before
        assert {i: flat.data_ptr() for i, flat in ring.cpu_flat.items()} == original_masters
        assert all(torch.equal(model.state_dict()[name], value) for name, value in expected.items())


def test_cpu_conversion_rebinding_is_detected_before_reuse(cpu_ring, monkeypatch):
    model, ring, _, allocations = cpu_ring(pool_blocks=3)
    ring.offload_to_cpu(model.blocks)
    initial_allocations = list(allocations)
    block = model.blocks[ring.stream_idx[1]]
    original_to = block.to
    calls = []

    def convert(*args, **kwargs):
        calls.append(args)
        result = original_to(*args, **kwargs)
        block.bias.data = block.bias.detach().clone().add_(9)
        return result

    monkeypatch.setattr(block, "to", convert)
    expected = {name: value.clone() for name, value in model.state_dict().items()}
    expected[f"blocks.{ring.stream_idx[1]}.bias"].add_(9)
    ring.prepare_block_devices_before_forward(model.blocks)
    assert len(calls) == 1
    assert allocations == initial_allocations * 2
    assert all(torch.equal(model.state_dict()[name], value) for name, value in expected.items())


def test_changed_layout_still_rejected_after_evacuating(cpu_ring):
    model, ring, _, _ = cpu_ring(pool_blocks=3)
    ring.offload_to_cpu(model.blocks)
    model.blocks[ring.stream_idx[1]].bias = torch.nn.Parameter(torch.ones(4))
    with pytest.raises(ValueError, match="incompatible with the trainable ring layout"):
        ring.prepare_block_devices_before_forward(model.blocks)


@pytest.mark.parametrize("writer", [mem_eff_save_file, save_file])
def test_both_checkpoint_writers_roundtrip_disjoint_pooled_views(cpu_ring, tmp_path, writer):
    model, ring, _, _ = cpu_ring(pool_blocks=3)
    owners = ring.checkpoint_to_cpu()
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    path = tmp_path / "weights.safetensors"
    writer(model.state_dict(), str(path))
    loaded = load_file(str(path))
    assert loaded.keys() == expected.keys()
    assert all(torch.equal(loaded[name], value) for name, value in expected.items())
    with torch.no_grad():
        for name, target in model.state_dict().items():
            target.zero_()
            target.copy_(loaded[name])
    ring.checkpoint_restore_devices(owners)
    assert all(torch.equal(model.state_dict()[name], value) for name, value in expected.items())


def test_dense_state_hooks_restore_pooled_masters_from_mmap(cpu_ring, tmp_path):
    transformer, ring, _, _ = cpu_ring(pool_blocks=3)
    network = SimpleNamespace(transformer=transformer)
    accelerator = SimpleNamespace(unwrap_model=lambda model: model, is_main_process=True)
    optimizer = torch.optim.SGD(transformer.parameters(), lr=0.1)
    hooks = DenseStateHooks(accelerator, network, optimizer)
    expected = {name: tensor.clone() for name, tensor in logical_state(transformer).items()}
    hooks.save([network], [logical_state(transformer)], str(tmp_path))
    hooks.complete_pending_state()
    with torch.no_grad():
        for tensor in logical_state(transformer).values():
            tensor.zero_()
    hooks.load([network], str(tmp_path))
    assert ring.in_slot == [ring.stream_idx[0]]
    assert all(torch.equal(logical_state(transformer)[name], value) for name, value in expected.items())


def test_pool_size_requires_trainable_ring_and_positive_count():
    args = SimpleNamespace(block_swap_pin_pool_blocks=0)
    with pytest.raises(ValueError, match="must be >= 1"):
        BlockSwapConfig.from_args(args, torch.device("cpu"), supports_backward=True)
    args.block_swap_pin_pool_blocks = 3
    with pytest.raises(ValueError, match="requires --block_swap_trainable_ring"):
        BlockSwapConfig.from_args(args, torch.device("cpu"), supports_backward=True)


@pytest.mark.parametrize("mem_eff", [True, False])
def test_h3_entry_weight_writer_uses_pooled_views(cpu_ring, tmp_path, mem_eff):
    from musubi_tuner.minimax_h3_train import MiniMaxH3FullFinetuneModule

    transformer, _, _, _ = cpu_ring(pool_blocks=3)
    model = MiniMaxH3FullFinetuneModule(transformer, mem_eff_save=mem_eff)
    expected = {name: tensor.clone() for name, tensor in transformer.state_dict().items()}
    path = tmp_path / "h3.safetensors"
    model.save_weights(str(path), None, None)
    loaded = load_file(str(path))
    assert loaded.keys() == expected.keys()
    assert all(torch.equal(loaded[name], value) for name, value in expected.items())


def test_h3_entry_parser_and_validation(monkeypatch):
    from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer, create_parser

    parser = create_parser()
    default = parser.parse_args(["--sdpa"])
    assert default.block_swap_pin_pool_blocks == 1
    args = parser.parse_args(
        [
            "--sdpa",
            "--blocks_to_swap",
            "4",
            "--block_swap_trainable_ring",
            "--use_pinned_memory_for_block_swap",
            "--block_swap_pin_pool_blocks",
            "11",
        ]
    )
    MiniMaxH3Trainer()._validate_full_finetune_args(args)
    config = BlockSwapConfig.from_args(args, torch.device("cuda"), supports_backward=True)
    assert config.pin_pool_blocks == 11
    monkeypatch.setattr("musubi_tuner.modules.custom_offloading_utils.TrainableBlockRingOffloader", lambda *args, **kwargs: kwargs)
    assert create_offloader("test", [], 50, 44, config)["pin_pool_blocks"] == 11
    args.block_swap_trainable_ring = False
    with pytest.raises(ValueError, match="requires --block_swap_trainable_ring"):
        MiniMaxH3Trainer()._validate_full_finetune_args(args)
    args.block_swap_pin_pool_blocks = 0
    with pytest.raises(ValueError, match="must be >= 1"):
        MiniMaxH3Trainer()._validate_full_finetune_args(args)


@pytest.mark.parametrize("stop,defer", [(0, False), (0, True), (1, True)])
@torch.no_grad()
def test_h3_defer_only_completed_replay(cpu_ring, stop, defer):
    from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer
    from musubi_tuner.minimax_h3_train_network import _finish_previous_backward

    model, ring, _, _ = cpu_ring(num_blocks=6, blocks_to_swap=2, ring_size=2)
    model.blocks_to_swap = 2
    model.offloader = ring
    _forward(model, ring)
    for index in reversed(ring.stream_idx[stop:]):
        ring.wait_for_block(index)
        model.blocks[index].weight.add_(1)
    master = ring.cpu_flat[index]
    version = master._version
    expected = model.blocks[index].weight.clone()
    _finish_previous_backward(model, defer)
    assert master._version == version + int(not defer or stop != 0)
    MiniMaxH3Transformer._begin_backward_arms(model)
    assert master._version == version + 1
    torch.testing.assert_close(ring._views(master)[0], expected)
