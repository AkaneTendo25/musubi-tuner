"""Correctness and fallback coverage for H3's opt-in owned LoRA up output."""

import io
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from musubi_tuner.networks.lora import LoRAModule
from musubi_tuner.networks.lora_minimax_h3 import create_arch_network


CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))


def _adapter(*, enabled=False, base_dtype=torch.float32, adapter_dtype=torch.float32, device="cpu", in_dim=8, out_dim=6, **kwargs):
    torch.manual_seed(42)
    base = nn.Linear(in_dim, out_dim, bias=False).to(device=device, dtype=base_dtype)
    adapter = LoRAModule("test", base, lora_dim=4, alpha=kwargs.pop("alpha", 4), **kwargs)
    adapter.lora_down.to(device=device, dtype=adapter_dtype)
    adapter.lora_up.to(device=device, dtype=adapter_dtype)
    if isinstance(adapter.lora_up, nn.ModuleList):
        for up in adapter.lora_up:
            nn.init.normal_(up.weight, std=0.1)
    else:
        nn.init.normal_(adapter.lora_up.weight, std=0.1)
    adapter.lora_owned_2d = enabled
    adapter.apply_to()
    return base, adapter


def _spy(monkeypatch, adapter):
    calls = []
    original = adapter._owned_2d_up_add

    def wrapped(lx, org):
        calls.append((lx.shape, lx.dtype, org.dtype))
        return original(lx, org)

    monkeypatch.setattr(adapter, "_owned_2d_up_add", wrapped)
    return calls


@pytest.mark.parametrize(
    "base_dtype,adapter_dtype,autocast",
    [
        (torch.float32, torch.float32, False),
        (torch.bfloat16, torch.bfloat16, False),
        (torch.bfloat16, torch.float32, True),
        (torch.float32, torch.float32, True),
    ],
)
@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_forward_and_all_gradients_match(monkeypatch, base_dtype, adapter_dtype, autocast, device):
    reference, reference_lora = _adapter(base_dtype=base_dtype, adapter_dtype=adapter_dtype, device=device)
    candidate, candidate_lora = _adapter(enabled=True, base_dtype=base_dtype, adapter_dtype=adapter_dtype, device=device)
    calls = _spy(monkeypatch, candidate_lora)
    torch.manual_seed(81)
    x = torch.randn(2, 7, 8, dtype=base_dtype, device=device, requires_grad=True)
    x_candidate = x.detach().clone().requires_grad_()
    grad = torch.randn(2, 7, 6, dtype=torch.bfloat16 if autocast else base_dtype, device=device)

    with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
        expected = reference(x)
        actual = candidate(x_candidate)
    assert calls and calls[0][1] == calls[0][2] == actual.dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected.backward(grad)
    actual.backward(grad)
    for lhs, rhs in (
        (x_candidate.grad, x.grad),
        (candidate_lora.lora_down.weight.grad, reference_lora.lora_down.weight.grad),
        (candidate_lora.lora_up.weight.grad, reference_lora.lora_up.weight.grad),
        (candidate.weight.grad, reference.weight.grad),
    ):
        torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)


@pytest.mark.parametrize("case", ["noncontiguous", "mixed_dtype", "scale", "multiplier", "split", "dropout", "2d"])
def test_unsupported_inputs_keep_regular_path(monkeypatch, case):
    kwargs = {}
    if case == "scale":
        kwargs["alpha"] = 2
    elif case == "multiplier":
        kwargs["multiplier"] = 0.5
    elif case == "split":
        kwargs["split_dims"] = [3, 3]
    elif case == "dropout":
        kwargs["dropout"] = 0.1
    base_dtype = torch.bfloat16 if case == "mixed_dtype" else torch.float32
    reference, _ = _adapter(base_dtype=base_dtype, **kwargs)
    candidate, adapter = _adapter(enabled=True, base_dtype=base_dtype, **kwargs)
    calls = _spy(monkeypatch, adapter)
    if case == "noncontiguous":
        x = torch.randn(7, 2, 8).transpose(0, 1)
        assert not x.is_contiguous()
    elif case == "2d":
        x = torch.randn(7, 8)
    else:
        x = torch.randn(2, 7, 8, dtype=base_dtype)
    torch.manual_seed(19)
    expected = reference(x)
    torch.manual_seed(19)
    actual = candidate(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not calls


@pytest.mark.parametrize("global_hook", [False, True])
def test_up_hooks_keep_original_three_dimensional_call(monkeypatch, global_hook):
    base, adapter = _adapter(enabled=True)
    calls = _spy(monkeypatch, adapter)
    seen = []

    def capture(module, inputs, output):
        if module is adapter.lora_up:
            seen.append((inputs[0].shape, output.shape))

    if global_hook:
        handle = nn.modules.module.register_module_forward_hook(capture)
    else:
        handle = adapter.lora_up.register_forward_hook(capture)
    try:
        base(torch.randn(2, 7, 8))
    finally:
        handle.remove()
    assert seen == [(torch.Size((2, 7, 4)), torch.Size((2, 7, 6)))]
    assert not calls


def test_actual_up_dtype_mismatch_restores_regular_add():
    _, adapter = _adapter(enabled=True)
    lx = torch.randn(2, 7, 4)
    org = torch.randn(2, 7, 6)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected_delta = adapter.lora_up(lx)
        assert expected_delta.dtype != org.dtype
        expected = adapter._match_org_dtype(adapter._fuse_delta(org, expected_delta, 1.0), org)
        actual = adapter._owned_2d_up_add(lx, org)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("reentrant", [False, True])
@pytest.mark.parametrize("device", ["cpu", CUDA])
def test_checkpoint_replay_and_state_restore(monkeypatch, reentrant, device):
    base_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    autocast = device == "cuda"
    reference, reference_lora = _adapter(device=device, base_dtype=base_dtype)
    candidate, candidate_lora = _adapter(enabled=True, device=device, base_dtype=base_dtype)
    calls = _spy(monkeypatch, candidate_lora)
    ref_optimizer = torch.optim.AdamW(reference_lora.parameters(), lr=0.01)
    opt_optimizer = torch.optim.AdamW(candidate_lora.parameters(), lr=0.01)

    def step(base, optimizer, x):
        optimizer.zero_grad()
        x = x.clone().requires_grad_()
        with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
            output = checkpoint(base, x, use_reentrant=reentrant)
        output.square().mean().backward()
        optimizer.step()
        return output.detach(), x.grad

    torch.manual_seed(311)
    x = torch.randn(2, 7, 8, dtype=base_dtype, device=device)
    ref_out, ref_grad = step(reference, ref_optimizer, x)
    opt_out, opt_grad = step(candidate, opt_optimizer, x)
    assert len(calls) == 2  # initial forward and recomputation
    torch.testing.assert_close(opt_out, ref_out, rtol=0, atol=0)
    torch.testing.assert_close(opt_grad, ref_grad, rtol=0, atol=0)

    reference.eval()
    candidate.eval()
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
        torch.testing.assert_close(candidate(x), reference(x), rtol=0, atol=0)
    state = io.BytesIO()
    torch.save({"adapter": candidate_lora.state_dict(), "optimizer": opt_optimizer.state_dict()}, state)
    state.seek(0)
    restored_state = torch.load(state, weights_only=True, map_location=device)
    restored, restored_lora = _adapter(enabled=True, device=device, base_dtype=base_dtype)
    restored_lora.load_state_dict(restored_state["adapter"])
    restored_optimizer = torch.optim.AdamW(restored_lora.parameters(), lr=0.01)
    restored_optimizer.load_state_dict(restored_state["optimizer"])
    candidate.train()
    restored.train()
    opt_out, opt_grad = step(candidate, opt_optimizer, x)
    restored_out, restored_grad = step(restored, restored_optimizer, x)
    torch.testing.assert_close(restored_out, opt_out, rtol=0, atol=0)
    torch.testing.assert_close(restored_grad, opt_grad, rtol=0, atol=0)
    for name, value in candidate_lora.state_dict().items():
        torch.testing.assert_close(restored_lora.state_dict()[name], value, rtol=0, atol=0)


@pytest.mark.parametrize("device", [CUDA])
def test_h3_fc1_geometry_bf16_autocast_parity(monkeypatch, device):
    base, adapter = _adapter(device=device, base_dtype=torch.bfloat16, adapter_dtype=torch.float32, in_dim=5376, out_dim=28672)
    base.requires_grad_(False)
    calls = _spy(monkeypatch, adapter)
    torch.manual_seed(111)
    x = torch.randn(1, 1808, 5376, device=device, dtype=torch.bfloat16)
    grad = torch.randn(1, 1808, 28672, device=device, dtype=torch.bfloat16)

    def run(enabled):
        adapter.lora_owned_2d = enabled
        adapter.zero_grad(set_to_none=True)
        inputs = x.detach().requires_grad_()
        with torch.autocast(device, dtype=torch.bfloat16):
            output = base(inputs)
        output.backward(grad)
        return (
            output.detach(),
            inputs.grad.detach().clone(),
            adapter.lora_down.weight.grad.detach().clone(),
            adapter.lora_up.weight.grad.detach().clone(),
        )

    expected = run(False)
    actual = run(True)
    assert calls and calls[0][1] == calls[0][2] == torch.bfloat16
    for candidate, reference in zip(actual, expected):
        torch.testing.assert_close(candidate, reference, rtol=0, atol=0)


@pytest.mark.parametrize("ring_size", [1, 2])
@pytest.mark.parametrize("device", [CUDA])
def test_h2d_streaming_checkpoint_and_restore(monkeypatch, ring_size, device):
    from musubi_tuner.minimax_h3.lora_streaming import install_lora_streaming_boundaries
    from musubi_tuner.modules.custom_offloading_utils import LoRAStreamOffloader

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=False)

        def forward(self, value):
            return torch.tanh(self.proj(value))

    def make(enabled):
        torch.manual_seed(440)
        blocks = nn.ModuleList(Block().to(torch.bfloat16).requires_grad_(False) for _ in range(4))
        adapters = nn.ModuleList()
        for index, block in enumerate(blocks):
            adapter = LoRAModule(f"block_{index}", block.proj, lora_dim=4, alpha=4)
            nn.init.normal_(adapter.lora_up.weight, std=0.1)
            adapter.lora_owned_2d = enabled
            adapter.apply_to()
            adapter.to(device)
            adapters.append(adapter)
        offloader = LoRAStreamOffloader(
            "test", list(blocks), 4, 2, True, torch.device(device), ring_size=ring_size, use_pinned_memory=True
        )
        install_lora_streaming_boundaries(SimpleNamespace(offloader=offloader, blocks=blocks), SimpleNamespace(unet_loras=adapters))
        offloader.prepare_block_devices_before_forward(list(blocks))
        optimizer = torch.optim.AdamW(adapters.parameters(), lr=0.01)
        return blocks, adapters, offloader, optimizer

    def forward(model, value, training):
        blocks, _, offloader, _ = model
        if training:
            offloader.reset_backward_arms()
        for index, block in enumerate(blocks):
            offloader.wait_for_block(index)
            value = checkpoint(block, value, use_reentrant=False) if training else block(value)
            offloader.submit_move_blocks_forward(list(blocks), index)
        return value

    def step(model, value):
        _, adapters, _, optimizer = model
        optimizer.zero_grad(set_to_none=True)
        inputs = value.detach().clone().requires_grad_()
        with torch.autocast(device, dtype=torch.bfloat16):
            output = forward(model, inputs, True)
        output.float().square().mean().backward()
        gradients = [inputs.grad.detach().clone()]
        gradients.extend(parameter.grad.detach().clone() for parameter in adapters.parameters())
        optimizer.step()
        return output.detach(), gradients

    def assert_equal(actual, expected):
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        for candidate, reference in zip(actual[1], expected[1]):
            torch.testing.assert_close(candidate, reference, rtol=0, atol=0)

    reference = make(False)
    candidate = make(True)
    calls = [_spy(monkeypatch, adapter) for adapter in candidate[1]]
    torch.manual_seed(91)
    value = torch.randn(2, 7, 8, device=device, dtype=torch.bfloat16)
    assert_equal(step(candidate, value), step(reference, value))
    assert all(spy for spy in calls)

    for model in (reference, candidate):
        model[2].set_forward_only(True)
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        expected = forward(reference, value, False)
        actual = forward(candidate, value, False)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for model in (reference, candidate):
        model[2].set_forward_only(False)
        model[2].prepare_block_devices_before_forward(list(model[0]))

    saved = io.BytesIO()
    torch.save({"adapters": candidate[1].state_dict(), "optimizer": candidate[3].state_dict()}, saved)
    saved.seek(0)
    state = torch.load(saved, weights_only=True, map_location=device)
    restored = make(True)
    restored[1].load_state_dict(state["adapters"])
    restored[3].load_state_dict(state["optimizer"])
    expected = step(reference, value)
    assert_equal(step(candidate, value), expected)
    assert_equal(step(restored, value), expected)
    for name, value in candidate[1].state_dict().items():
        torch.testing.assert_close(restored[1].state_dict()[name], value, rtol=0, atol=0)


class MiniMaxH3TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 6)


class _NetworkWrapper(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.module = network


def _accelerator():
    return SimpleNamespace(
        print=lambda *args: None,
        unwrap_model=lambda model: model.module if isinstance(model, _NetworkWrapper) else model,
    )


@pytest.mark.parametrize("route", ["fresh", "weights", "dim_from_weights"])
@pytest.mark.parametrize("enabled", [False, True])
def test_h3_flag_reaches_fresh_and_restored_networks(monkeypatch, tmp_path, route, enabled):
    from safetensors.torch import save_file

    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser

    flags = ["--sdpa", "--network_module", "musubi_tuner.networks.lora_minimax_h3", "--network_dim", "4", "--network_alpha", "4"]
    if route != "fresh":
        source = MiniMaxH3TransformerBlock()
        source_network = create_arch_network(1.0, 4, 4, None, [], source)
        source_network.apply_to(None, source, apply_text_encoder=False, apply_unet=True)
        nn.init.normal_(source_network.unet_loras[0].lora_up.weight, std=0.1)
        weights_path = tmp_path / "adapter.safetensors"
        save_file(source_network.state_dict(), str(weights_path))
        flags.extend(["--network_weights", str(weights_path)])
    if route == "dim_from_weights":
        flags.append("--dim_from_weights")
    if enabled:
        flags.append("--h3_lora_owned_2d")
    args = create_parser().parse_args(flags)
    assert args.h3_lora_owned_2d is enabled

    trainer = MiniMaxH3NetworkTrainer()
    accelerator = _accelerator()
    target = MiniMaxH3TransformerBlock()
    network = trainer._build_network(args, accelerator, target, None, torch.float32)
    adapter = network.unet_loras[0]
    calls = _spy(monkeypatch, adapter)
    assert not adapter.lora_owned_2d
    inputs = torch.randn(2, 7, 8)
    expected = target.proj(inputs)
    trainer.on_train_start(args, accelerator, _NetworkWrapper(network), target, None)
    actual = target.proj(inputs)
    assert adapter.lora_owned_2d is enabled
    assert bool(calls) is enabled
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert trainer.extra_metadata(args)["ss_h3_lora_owned_2d"] == str(enabled)


def test_h3_owned_2d_rejects_sds_and_missing_adapters():
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser

    args = create_parser().parse_args(["--sdpa", "--h3_lora_owned_2d"])
    trainer = MiniMaxH3NetworkTrainer()
    accelerator = _accelerator()
    target = MiniMaxH3TransformerBlock()
    network = create_arch_network(1.0, 4, 4, None, [], target, sds="true")
    network.apply_to(None, target, apply_text_encoder=False, apply_unet=True)
    with pytest.raises(ValueError, match="SDS-LoRA"):
        trainer.on_train_start(args, accelerator, _NetworkWrapper(network), target, None)
    assert not network.unet_loras[0].lora_owned_2d
    with pytest.raises(RuntimeError, match="no standard LoRA modules"):
        trainer.on_train_start(args, accelerator, _NetworkWrapper(nn.Linear(2, 2)), target, None)
