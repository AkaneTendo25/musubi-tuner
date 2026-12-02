from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from musubi_tuner.minimax_h3.lora_streaming import install_lora_streaming_boundaries
from musubi_tuner.modules.custom_offloading_utils import LoRAStreamOffloader
from musubi_tuner.networks.lora import LoRAModule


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
