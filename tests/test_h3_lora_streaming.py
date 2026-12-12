from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from musubi_tuner.minimax_h3.lora_streaming import install_lora_streaming_boundaries
from musubi_tuner.modules.custom_offloading_utils import LoRAStreamOffloader
from musubi_tuner.networks.lora import LoRAModule


def test_pooled_lora_masters_require_pinned_block_streaming():
    from musubi_tuner.minimax_h3_train_network import create_parser
    from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig

    args = create_parser().parse_args(["--block_swap_h2d_only", "--gradient_checkpointing", "--block_swap_pin_pool_blocks", "3"])
    with pytest.raises(ValueError, match="pinned block-level"):
        BlockSwapConfig.from_args(args, torch.device("cuda"), supports_backward=True)
    args.use_pinned_memory_for_block_swap = True
    assert BlockSwapConfig.from_args(args, torch.device("cuda"), supports_backward=True).pin_pool_blocks == 3
    args.block_swap_granularity = "layer"
    with pytest.raises(ValueError, match="pinned block-level"):
        BlockSwapConfig.from_args(args, torch.device("cuda"), supports_backward=True)


@pytest.mark.parametrize("enabled", [False, True])
def test_frozen_prefix_boundary_preserves_checkpoint_order(enabled):
    events = []

    class Block(nn.Sequential):
        def forward(self, value):
            events.append("forward")
            return super().forward(value)

    block = Block(nn.Linear(8, 8)).requires_grad_(False)
    adapter = LoRAModule("linear", block[0], lora_dim=4)
    adapter.apply_to()
    adapter.enabled = enabled
    with torch.no_grad():
        adapter.lora_up.weight.fill_(0.25)
    offloader = LoRAStreamOffloader.__new__(LoRAStreamOffloader)
    offloader.is_stream = [True, False]
    offloader.remove_handles = []
    offloader._wait_ctx = "fwd"
    offloader.wait_for_block = lambda index: events.append(("wait", index))
    offloader.retire_backward_arm = lambda index: True
    block.register_full_backward_pre_hook(offloader._create_backward_pre_hook(1))
    block.register_full_backward_hook(offloader._create_backward_hook(1))
    transformer = SimpleNamespace(offloader=offloader, blocks=(nn.Identity(), block))
    install_lora_streaming_boundaries(transformer, SimpleNamespace(unet_loras=(adapter,)))

    value = torch.ones(4, 8)
    output = checkpoint(block, value, use_reentrant=False)
    if enabled:
        output.sum().backward()
        assert events == ["forward", ("wait", 1), "forward", ("wait", 0)]
        assert adapter.lora_down.weight.grad is not None
    else:
        assert events == ["forward"]
        assert not output.requires_grad
    assert not value.requires_grad


@pytest.mark.parametrize("h3", [False, True], ids=["standalone", "h3"])
@pytest.mark.parametrize("mode", ["frozen", "grad", "eager", "eval"])
def test_streamed_adapter_retires_after_replay(monkeypatch, h3, mode):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=False).requires_grad_(False)
            self.adapter = nn.Parameter(torch.ones(8))

        def forward(self, value):
            return self.proj(value) * self.adapter

    if h3:
        from test_minimax_h3_model import _tiny_config, _tiny_inputs

        from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer

        model = MiniMaxH3Transformer(_tiny_config(num_layers=5)).requires_grad_(False)
        model.enable_gradient_checkpointing()
        model.gradient_checkpointing = mode != "eager"
        blocks = model.blocks
        layer = blocks[4].mlp.fc1
        adapter = LoRAModule("linear", layer, lora_dim=4)
        adapter.apply_to()
        parameter = adapter.lora_up.weight
        state = model._prepare(**_tiny_inputs())
        value = state.hidden_states
    else:
        blocks = [Block() for _ in range(5)]
        layer = blocks[4].proj
        parameter = blocks[4].adapter
        value = torch.ones(4, 8)
    value.requires_grad_(mode == "grad")

    # Keep the actual hook registration, slot copies and Parameter rebindings.
    copier = SimpleNamespace(
        reset=lambda: None,
        submit=lambda key, dst, src, event: dst.copy_(src),
        wait=lambda key: None,
    )
    monkeypatch.setattr("musubi_tuner.modules.custom_offloading_utils._StagedCopier", lambda *args, **kwargs: copier)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(record_event=lambda: None))
    ring = LoRAStreamOffloader("test", blocks, 5, 5, True, torch.device("cuda"), ring_size=2, use_pinned_memory=False)
    ring.device = torch.device("cpu")
    ring.prepare_block_devices_before_forward(blocks)
    if h3:
        model.blocks_to_swap = 5
        model.offloader = ring
    master = layer.weight
    ring._load(3, 1)
    ring._load(4, 0)
    resident = layer.weight
    assert resident is not master
    events = []
    load, wait = ring._load, ring.wait_for_block

    def record_load(rank, slot, ctx="fwd"):
        events.append(("load", rank))
        load(rank, slot, ctx)

    def record_wait(index):
        events.append(("wait", index))
        wait(index)

    def record_forward(module, args):
        events.append(("replay" if events else "forward", 4))
        assert layer.weight is resident

    ring._load = record_load
    ring.wait_for_block = record_wait
    blocks[4].register_forward_pre_hook(record_forward)
    with torch.set_grad_enabled(mode != "eval"):
        if h3:
            output = model._run_block(blocks[4], 4, state)
        elif mode == "eager":
            output = blocks[4](value)
        else:
            output = checkpoint(blocks[4], value, use_reentrant=False)
    if mode == "eval":
        assert not output.requires_grad
        assert events == [("forward", 4)]
        assert layer.weight is resident
        return

    output.sum().backward()
    expected = [("forward", 4), ("wait", 4)]
    if mode != "eager":
        expected.append(("replay", 4))
    assert events == [*expected, ("load", 2), ("wait", 3)]
    assert layer.weight is master
    assert parameter.grad is not None
    assert value.requires_grad == (mode == "grad")
    assert (value.grad is not None) == (mode == "grad")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA block swap")
@pytest.mark.parametrize("algo,pool", [("nora", 1), ("lokr", 3), ("loha", 3)])
def test_named_lora_range_replays_first_trainable_block_on_device(algo, pool):
    from test_minimax_h3_model import _tiny_config, _tiny_inputs

    from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser
    from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig
    from musubi_tuner.networks.lora_minimax_h3 import create_arch_network

    args = create_parser().parse_args(["--sdpa", "--h3_lora_targets", "attention:20-49;mlp:20-49"])
    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)
    device = torch.device("cuda")
    model = MiniMaxH3Transformer(_tiny_config(num_layers=50)).requires_grad_(False)
    model.enable_gradient_checkpointing()
    model.enable_block_swap(
        38, BlockSwapConfig(device=device, supports_backward=True, h2d_only=True, use_pinned_memory=True, pin_pool_blocks=pool)
    )
    options = dict(item.split("=", 1) for item in args.network_args)
    options.update({"nora": {"nora": "forward"}, "loha": {"algo": "loha"}, "lokr": {"algo": "lokr", "factor": "8"}}[algo])
    network = create_arch_network(1.0, 4, 4, None, [], model, **options)
    network.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
    network.to(device)
    model.move_to_device_except_swap_blocks(device)
    model.prepare_block_swap_before_forward()
    install_lora_streaming_boundaries(model, network)
    assert model.offloader.is_stream[20]
    flats = list(model.offloader.cpu_flat.values())
    assert len({flat.untyped_storage().data_ptr() for flat in flats}) == (38 + pool - 1) // pool
    assert len({flat.data_ptr() for flat in flats}) == 38
    assert all(flat.is_pinned() and flat.data_ptr() % 256 == 0 for flat in flats)
    assert len(network.unet_loras) == 120
    first = [adapter for adapter in network.unet_loras if "_blocks_20_" in adapter.lora_name]
    assert len(first) == 4

    inputs = {key: value.to(device) for key, value in _tiny_inputs().items()}
    output = model(**inputs)
    assert model.blocks[20].adaln_proj.linear.weight.device.type == "cpu"
    (output.video.square().mean() + output.audio.square().mean()).backward()
    for adapter in first:
        if algo == "nora":
            grad = adapter.lora_up.weight.grad
        elif algo == "loha":
            grad = adapter.hada_w2_a.grad
        else:
            grad = adapter.lokr_w2.grad
        assert grad is not None and grad.is_cuda and torch.isfinite(grad).all() and grad.count_nonzero()
