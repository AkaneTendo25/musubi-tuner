import copy
from types import SimpleNamespace

import pytest
import torch
from accelerate import Accelerator
from safetensors.torch import save_file
from torch import nn

from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser
from musubi_tuner.training.trainer_base import NetworkTrainer


class MiniMaxH3TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Linear(4, 4, bias=False)
        self.ff = nn.Linear(4, 4, bias=False)

    def forward(self, inputs):
        return self.ff(self.attn(inputs))


class _Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([MiniMaxH3TransformerBlock()])

    def forward(self, inputs):
        return self.blocks[0](inputs)


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _build(route, weights=None, ratio=None, module="networks.lora_minimax_h3", alpha=2, nora=None):
    torch.manual_seed(11)
    model = _Transformer()
    flags = ["--sdpa", "--network_module", module, "--network_dim", "2", "--network_alpha", str(alpha)]
    if route != "fresh":
        flags.extend(["--network_weights", str(weights)])
    if route == "dim_from_weights":
        flags.append("--dim_from_weights")
    if ratio is not None:
        flags.extend(["--network_args", "loraplus_lr_ratio=9", f"loraplus_lr_ratio={ratio}"])
    if nora is not None:
        flags.extend([f"nora={nora}"] if ratio is not None else ["--network_args", f"nora={nora}"])
    args = create_parser().parse_args(flags)
    accelerator = SimpleNamespace(device=torch.device("cpu"), print=lambda *_a, **_kw: None)
    network = MiniMaxH3NetworkTrainer()._build_network(args, accelerator, model, None, torch.float32)
    if route == "fresh":
        for lora in network.unet_loras:
            nn.init.constant_(lora.lora_up.weight, 0.1)
    return model, network


@pytest.mark.parametrize("mode", ["forward", "init"])
def test_nora_with_inferred_rank_keeps_forward_policy_and_loraplus(adapter_weights, mode):
    model, network = _build("dim_from_weights", adapter_weights, ratio="2", nora=mode)
    reference, _ = _build("weights", adapter_weights, ratio="2", nora=mode)
    assert {m.nora for m in network.unet_loras} == {mode}
    x = torch.randn(4, 4)
    torch.testing.assert_close(model(x), reference(x))
    assert [g["lr"] for g in network.prepare_optimizer_params(unet_lr=0.01)[0]] == [0.01, 0.02]


def test_inferred_rank_rejects_bad_nora(adapter_weights):
    with pytest.raises(ValueError, match="nora"):
        _build("dim_from_weights", adapter_weights, nora="typo")


@pytest.fixture
def adapter_weights(tmp_path):
    _, network = _build("fresh")
    path = tmp_path / "adapter.safetensors"
    save_file(network.state_dict(), str(path))
    return path


@pytest.mark.parametrize("route", ["fresh", "weights", "dim_from_weights"])
@pytest.mark.parametrize("module", ["networks.lora_minimax_h3", "musubi_tuner.networks.lora_minimax_h3"])
@pytest.mark.parametrize("ratio", [None, "0", "0.5", "1", "2"])
def test_loraplus_optimizer_groups(route, module, ratio, adapter_weights):
    _, network = _build(route, adapter_weights, ratio, module)
    groups, descriptions = network.prepare_optimizer_params(unet_lr=0.01)
    down = {id(lora.lora_down.weight) for lora in network.unet_loras}
    up = {id(lora.lora_up.weight) for lora in network.unet_loras}
    assert down and up
    grouped = [{id(param) for param in group["params"]} for group in groups]

    if ratio is None:
        assert descriptions == ["unet"]
        assert grouped == [down | up]
        assert [group["lr"] for group in groups] == [0.01]
    elif ratio == "0":
        assert descriptions == ["unet"]
        assert grouped == [down]
        assert [group["lr"] for group in groups] == [0.01]
        network.prepare_grad_etc(None)
        assert all(not lora.lora_up.weight.requires_grad for lora in network.unet_loras)
    else:
        assert descriptions == ["unet", "unet plus"]
        assert grouped == [down, up]
        assert [group["lr"] for group in groups] == [0.01, 0.01 * float(ratio)]


@pytest.mark.parametrize("route", ["fresh", "weights", "dim_from_weights"])
def test_loraplus_invalid_ratio_uses_existing_float_validation(route, adapter_weights):
    with pytest.raises(ValueError, match="could not convert string to float"):
        _build(route, adapter_weights, "None")


@pytest.mark.parametrize("ratio", [-1, float("nan"), float("inf")])
def test_invalid_loraplus_ratio_rejected_on_creation_resume_and_grouping(ratio, adapter_weights):
    for route in ("fresh", "weights", "dim_from_weights"):
        with pytest.raises(ValueError, match="loraplus_lr_ratio"):
            _build(route, adapter_weights, ratio)
    _, network = _build("fresh")
    with pytest.raises(ValueError, match="loraplus_lr_ratio"):
        network.set_loraplus_lr_ratio(ratio)
    network.loraplus_lr_ratio = ratio
    with pytest.raises(ValueError, match="loraplus_lr_ratio"):
        network.prepare_optimizer_params()


@pytest.mark.parametrize("parent", [False, True])
def test_alpha_reload_updates_forward_scale(parent):
    model, network = _build("fresh", alpha=1)
    module = network.unet_loras[0]
    assert module.scale == 0.5
    with torch.no_grad():
        for layer in (model.blocks[0].attn, model.blocks[0].ff):
            layer.weight.zero_()
        module.lora_down.weight.fill_(1)
        module.lora_up.weight.fill_(1)
    target = network if parent else module
    state = target.state_dict()
    state[f"{module.lora_name}.alpha" if parent else "alpha"] = torch.tensor(2.0)
    target.load_state_dict(state)
    assert module.scale == 1.0
    assert torch.equal(module(torch.ones(1, 4)), torch.full((1, 4), 8.0))


def test_dim_from_weights_leaves_non_h3_networks_alone(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(NetworkTrainer, "_build_network", lambda *_args: sentinel)
    args = SimpleNamespace(dim_from_weights=True, network_module="custom.lora_minimax_h3", network_args=["loraplus_lr_ratio=2"])
    assert MiniMaxH3NetworkTrainer()._build_network(args, None, None, None, None) is sentinel


def _optimizer(network):
    groups, _ = network.prepare_optimizer_params(unet_lr=0.01)
    return torch.optim.AdamW(groups, lr=0.01)


def _step(model, optimizer):
    inputs = torch.tensor([[0.5, -0.75, 0.25, 1.0], [-0.5, 0.25, 0.75, -1.0]])
    model(inputs).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _prepare(network):
    accelerator = Accelerator(cpu=True)
    optimizer = _optimizer(network)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=1.0)
    network, optimizer, scheduler = accelerator.prepare(network, optimizer, scheduler)
    return accelerator, network, optimizer, scheduler


def _resume(accelerator, state_dir):
    args = SimpleNamespace(resume=str(state_dir), resume_from_huggingface=False, resume_as_new_shard=False)
    return MiniMaxH3NetworkTrainer().resume_from_local_or_hf_if_specified(accelerator, args)


@pytest.mark.parametrize("route", ["fresh", "weights", "dim_from_weights"])
@pytest.mark.parametrize("ratio", [None, "0", "0.5", "1", "2"])
def test_accelerate_resume_restores_optimizer_and_continues(tmp_path, adapter_weights, route, ratio):
    model, network = _build(route, adapter_weights, ratio)
    accelerator, network, optimizer, scheduler = _prepare(network)
    _step(model, optimizer)
    scheduler.step()
    state_dir = tmp_path / "state"
    accelerator.save_state(str(state_dir))
    assert optimizer.state
    assert any(torch.count_nonzero(optimizer.state[lora.lora_down.weight]["exp_avg"]).item() for lora in network.unet_loras)
    saved_optimizer = copy.deepcopy(optimizer.state_dict())
    _step(model, optimizer)
    scheduler.step()

    resumed_model, resumed_network = _build(route, adapter_weights, ratio)
    resumed_accelerator, resumed_network, resumed_optimizer, resumed_scheduler = _prepare(resumed_network)
    assert _resume(resumed_accelerator, state_dir) == 1
    torch.testing.assert_close(resumed_optimizer.state_dict(), saved_optimizer, rtol=0, atol=0)
    _step(resumed_model, resumed_optimizer)
    resumed_scheduler.step()
    for name, value in network.state_dict().items():
        torch.testing.assert_close(resumed_network.state_dict()[name], value, rtol=0, atol=0)
    assert [group["lr"] for group in resumed_optimizer.param_groups] == [group["lr"] for group in optimizer.param_groups]


@pytest.mark.parametrize("ratio", ["0", "0.5", "1", "2"])
def test_legacy_dim_from_weights_state_rejects_new_ratio_without_rewriting_optimizer(tmp_path, adapter_weights, ratio):
    # Older dim-derived networks ignored the ratio and therefore saved this one-group state.
    model, network = _build("dim_from_weights", adapter_weights)
    accelerator, network, optimizer, scheduler = _prepare(network)
    _step(model, optimizer)
    scheduler.step()
    state_dir = tmp_path / "legacy-state"
    accelerator.save_state(str(state_dir))
    optimizer_path = state_dir / "optimizer.bin"
    saved_optimizer = optimizer_path.read_bytes()

    _, resumed_network = _build("dim_from_weights", adapter_weights, ratio)
    resumed_accelerator, resumed_network, resumed_optimizer, resumed_scheduler = _prepare(resumed_network)
    with pytest.raises(ValueError, match="parameter group"):
        _resume(resumed_accelerator, state_dir)
    assert optimizer_path.read_bytes() == saved_optimizer
