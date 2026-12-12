from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from test_minimax_h3_model import _tiny_config, _tiny_inputs
from torch import nn

from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser
from musubi_tuner.networks import lokr, lora_minimax_h3


def _build(flags, model):
    args = create_parser().parse_args(["--sdpa", "--network_dim", "8", "--network_alpha", "8", *flags])
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)
    accelerator = SimpleNamespace(device=torch.device("cpu"), print=lambda *_a, **_kw: None)
    return trainer._build_network(args, accelerator, model, None, torch.float32)


@pytest.mark.parametrize("shape", [(3, 512), (2, 3, 512)])
@pytest.mark.parametrize("rank,full", [(8, False), (32, False), (8, True)])
def test_lokr_forward_gradients_and_merge(shape, rank, full):
    torch.manual_seed(12)
    base = nn.Linear(512, 256).requires_grad_(False)
    adapter = lokr.LoKrModule("proj", base, 0.7, rank, 4, factor=8, full_matrix=full)
    adapter.apply_to()
    x = torch.randn(shape, requires_grad=True)
    original = nn.functional.linear(x, base.weight, base.bias)
    torch.testing.assert_close(base(x), original)
    with torch.no_grad():
        (adapter.lokr_w2 if adapter.use_w2 else adapter.lokr_w2_b).normal_()
    w2 = adapter.lokr_w2 if full or rank == 32 else adapter.lokr_w2_a @ adapter.lokr_w2_b
    delta = torch.kron(adapter.lokr_w1, w2) * (0.7 if full or rank == 32 else 0.35)
    expected = nn.functional.linear(x, base.weight + delta, base.bias)
    actual = base(x)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(adapter.delta_norm_sq(), delta.square().sum())
    params = [x, *adapter.parameters()]
    grad = torch.randn_like(actual)
    for a, b in zip(torch.autograd.grad(actual, params, grad), torch.autograd.grad(expected, params, grad)):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    sd = {"proj." + k: v for k, v in adapter.state_dict().items()}
    keys = set(sd)
    merged = lokr.merge_weights_to_tensor(base.weight.clone(), "proj", sd, keys, 0.7, x.device)
    assert not keys
    torch.testing.assert_close(merged, base.weight + delta)
    adapter.enabled = False
    torch.testing.assert_close(base(x), original)


class WanAttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(512, 256)


def test_full_lokr_uses_per_axis_divisors_and_bf16_autocast():
    base = nn.Linear(15, 18, bias=False)
    adapter = lokr.LoKrModule("proj", base, lora_dim=8, alpha=8, factor=8, full_matrix=True)
    assert adapter.lokr_w1.shape == (6, 5)
    assert adapter.lokr_w2.shape == (3, 3)
    adapter.apply_to()
    with torch.no_grad():
        adapter.lokr_w2.normal_()
    x = torch.randn(2, 4, 15, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = base(x)
    assert y.dtype == torch.bfloat16
    expected = nn.functional.linear(x, base.weight + torch.kron(adapter.lokr_w1, adapter.lokr_w2))
    torch.testing.assert_close(y.float(), expected, rtol=0.03, atol=0.03)
    y.sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in (x, *adapter.parameters()))


@pytest.mark.parametrize("rank", [8, 32])
def test_generic_lokr_infers_nondefault_factor(tmp_path, rank):
    flags = ["--network_module", "networks.lokr", "--network_dim", str(rank)]
    network = _build(flags + ["--network_args", "factor=8"], nn.Sequential(WanAttentionBlock()))
    path = tmp_path / "weights.safetensors"
    network.save_weights(str(path), torch.float32, {})
    restored = _build(flags + ["--network_weights", str(path), "--dim_from_weights"], nn.Sequential(WanAttentionBlock()))
    assert restored.unet_loras[0].lokr_w1.shape == (8, 8)
    assert restored.unet_loras[0].use_w2 == (rank == 32)
    torch.testing.assert_close(restored.state_dict(), network.state_dict())


@pytest.mark.parametrize(
    "options",
    [
        ["--network_module", "networks.lokr", "--network_args", "factor=8"],
        ["--network_args", "algo=lokr", "fraction=8"],
    ],
)
def test_h3_lokr_training_export_and_inference(tmp_path, options):
    torch.manual_seed(10)
    model = MiniMaxH3Transformer(_tiny_config()).requires_grad_(False)
    inputs = _tiny_inputs()
    initial = model(**inputs).video
    network = _build(["--h3_lora_targets", "attention:1;mlp:1", *options], model)
    assert len(network.unet_loras) == 4
    for m in network.unet_loras:
        assert "_blocks_1_" in m.lora_name and m.use_w2 and m.alpha.item() == 1
        assert m.lokr_w1.shape == (8, 8)
    opt = torch.optim.AdamW(network.parameters(), lr=1e-3)
    for _ in range(2):
        opt.zero_grad()
        out = model(**inputs)
        (out.video.square().mean() + out.audio.square().mean()).backward()
        opt.step()
    assert all(p.grad is not None and p.grad.count_nonzero() and p.grad.isfinite().all() for p in network.parameters())
    live = model(**inputs).video
    assert not torch.equal(live, initial)
    network.set_enabled(False)
    torch.testing.assert_close(model(**inputs).video, initial)
    path = tmp_path / "h3.safetensors"
    network.save_weights(str(path), torch.float32, {})
    weights = load_file(path)
    assert len(weights) == 12
    restored = lora_minimax_h3.create_arch_network_from_weights(1, weights, unet=model, for_inference=True)
    restored.apply_to(None, model, False, True)
    restored.load_state_dict(weights, strict=True)
    torch.testing.assert_close(model(**inputs).video, live)
    restored.set_multiplier(0)
    torch.testing.assert_close(model(**inputs).video, initial)
    loaded = _build(["--network_weights", str(path), "--dim_from_weights"], model)
    torch.testing.assert_close(loaded.state_dict(), weights)
    torch.testing.assert_close(model(**inputs).video, live)
    loaded.set_enabled(False)
    accelerator = SimpleNamespace(device=torch.device("cpu"), print=lambda *_a, **_kw: None)
    overlay = MiniMaxH3NetworkTrainer()._frozen_lora_from_weights(weights, 1, accelerator, model, "overlay", str(path))
    assert all(not p.requires_grad for p in overlay.parameters())
    torch.testing.assert_close(model(**inputs).video, live)


@pytest.mark.parametrize("module", [lokr, lora_minimax_h3])
@pytest.mark.parametrize("mixed", [False, True])
def test_h3_rejects_decomposed_lokr_on_reload(module, mixed):
    name = "lora_unet_blocks_0_attn_out_proj"
    weights = {
        name + ".lokr_w1": torch.ones(8, 8),
        name + ".lokr_w2_a": torch.ones(4, 1),
        name + ".lokr_w2_b": torch.ones(1, 4),
        name + ".alpha": torch.tensor(1.0),
    }
    if mixed:
        weights[name + ".lokr_w2"] = torch.ones(4, 4)
    with pytest.raises(ValueError, match="full-matrix LoKr"):
        module.create_arch_network_from_weights(1, weights, unet=MiniMaxH3Transformer(_tiny_config()))


def test_h3_base_lokr_merge():
    from musubi_tuner.minimax_h3.model_loader import _merge_base_loras_into_int8_state_dict

    w1, w2 = torch.randn(4, 3), torch.randn(2, 5)
    key = "blocks.0.attn.proj.weight"
    base = torch.randn(8, 15)
    state = {key: base.clone()}
    name = "lora_unet_blocks_0_attn_proj"
    weights = {name + ".lokr_w1": w1, name + ".lokr_w2": w2, name + ".alpha": torch.tensor(1.0)}
    assert _merge_base_loras_into_int8_state_dict(state, [weights], [0.25], calc_device=torch.device("cpu")) == ([1], 0)
    torch.testing.assert_close(state[key], base + 0.25 * torch.kron(w1, w2))
    del weights[name + ".lokr_w2"]
    with pytest.raises(ValueError, match="LoKr"):
        _merge_base_loras_into_int8_state_dict(state, [weights], [0.25], calc_device=torch.device("cpu"))


@pytest.mark.parametrize(
    "args",
    [
        ["factor=8"],
        ["fraction=8"],
        ["algo=oops"],
        ["lokr=true"],
        ["algo=lokr", "lokr_factor=4"],
        ["algo=lokr", "fraction=8", "factor=4"],
        ["algo=lokr", "factor=0"],
        ["algo=lokr", "nora=forward"],
        ["algo=lokr", "loraplus_lr_ratio=2"],
        ["algo=lokr", "sds=True"],
    ],
)
def test_bad_h3_lokr_config_is_not_ignored(args):
    with pytest.raises(ValueError, match="LoKr|SDS"):
        _build(["--network_args", *args], MiniMaxH3Transformer(_tiny_config()))


@pytest.mark.parametrize("flag", ["--h3_lora_owned_2d", "--h3_lora_fused_bf16"])
def test_h3_lokr_rejects_lora_only_fast_paths(flag):
    with pytest.raises(ValueError, match="LoKr"):
        _build([flag, "--network_args", "algo=lokr"], MiniMaxH3Transformer(_tiny_config()))
