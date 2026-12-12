from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors.torch import load_file
from test_h3_lokr import _build
from test_minimax_h3_model import _tiny_config, _tiny_inputs

from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer
from musubi_tuner.minimax_h3.model_loader import _merge_base_loras_into_int8_state_dict
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer
from musubi_tuner.networks import loha, lora_minimax_h3


@pytest.mark.parametrize("rank,factorized", [(4, False), (8, True), (19, True)])
def test_loha_gradients_toggle_and_merge(rank, factorized):
    torch.manual_seed(12)
    base = nn.Linear(31, 27).requires_grad_(False)
    adapter = loha.LoHaModule("proj", base, 0.7, rank, 4, factorized=factorized)
    adapter.apply_to()
    x = torch.randn(2, 3, 31, requires_grad=True)
    original = nn.functional.linear(x, base.weight, base.bias)
    torch.testing.assert_close(base(x), original)
    with torch.no_grad():
        adapter.hada_w2_a.normal_()
    a, b, c, d = adapter.parameters()
    delta = ((a @ b) * (c @ d)) * (0.7 * 4 / rank)
    expected = nn.functional.linear(x, base.weight + delta, base.bias)
    actual = base(x)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(adapter.delta_norm_sq(), delta.square().sum())
    params = [x, a, b, c, d]
    grad = torch.randn_like(actual)
    for left, right in zip(torch.autograd.grad(actual, params, grad), torch.autograd.grad(expected, params, grad)):
        torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-5)
    adapter.enabled = False
    torch.testing.assert_close(base(x), original)
    key = "blocks.0.attn.proj.weight"
    state = {key: base.weight.clone()}
    weights = {"lora_unet_blocks_0_attn_proj." + k: v for k, v in adapter.state_dict().items()}
    assert _merge_base_loras_into_int8_state_dict(state, [weights], [0.7], calc_device=x.device) == ([1], 0)
    torch.testing.assert_close(state[key], base.weight + delta)


@pytest.mark.parametrize("options", [["--network_module", "networks.loha"], ["--network_args", "algo=loha"]])
def test_h3_loha_training_and_reload(tmp_path, options):
    torch.manual_seed(10)
    model = MiniMaxH3Transformer(_tiny_config()).requires_grad_(False)
    inputs = _tiny_inputs()
    initial = model(**inputs).video
    flags = ["--h3_lora_targets", "attention:1;mlp:1", *options]
    network = _build(["--network_alpha", "4", *flags], model)
    assert len(network.unet_loras) == 4
    assert all("_blocks_1_" in m.lora_name and m.factorized and m.scale == 0.5 for m in network.unet_loras)
    opt = torch.optim.AdamW(network.parameters(), lr=1e-3)
    for _ in range(2):
        opt.zero_grad()
        out = model(**inputs)
        (out.video.square().mean() + out.audio.square().mean()).backward()
        opt.step()
    assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.count_nonzero() for p in network.parameters())
    live = model(**inputs).video
    assert not torch.equal(live, initial)
    network.set_enabled(False)
    torch.testing.assert_close(model(**inputs).video, initial)
    path = tmp_path / "h3.safetensors"
    network.save_weights(str(path), torch.float32, {})
    weights = load_file(path)
    assert len(weights) == 20
    restored = lora_minimax_h3.create_arch_network_from_weights(1, weights, unet=model, for_inference=True)
    restored.apply_to(None, model, False, True)
    restored.load_state_dict(weights, strict=True)
    torch.testing.assert_close(model(**inputs).video, live)
    restored.set_multiplier(0)
    torch.testing.assert_close(model(**inputs).video, initial)
    for mode in [flags, ["--dim_from_weights"], ["--dim_from_weights", "--network_module", "networks.loha"]]:
        loaded = _build(["--network_weights", str(path), *mode], model)
        torch.testing.assert_close(loaded.state_dict(), weights)
        torch.testing.assert_close(model(**inputs).video, live)
        loaded.set_enabled(False)
    accelerator = SimpleNamespace(device=torch.device("cpu"), print=lambda *_a, **_kw: None)
    overlay = MiniMaxH3NetworkTrainer()._frozen_lora_from_weights(weights, 1, accelerator, model, "overlay", str(path))
    assert all(not p.requires_grad for p in overlay.parameters())
    torch.testing.assert_close(model(**inputs).video, live)


@pytest.mark.parametrize("option", ["nora=forward", "sds=True", "loraplus_lr_ratio=2", "init=bimi", "factor=8", "rank_dropout=0.1"])
def test_h3_loha_rejects_incompatible_options(option):
    with pytest.raises(ValueError, match="LoHa|SDS"):
        _build(["--network_args", "algo=loha", option], MiniMaxH3Transformer(_tiny_config()))


@pytest.mark.parametrize("bad_key", ["hada_w2_b", "lora_down.weight", "lokr_w1", "alpha"])
def test_h3_loha_rejects_invalid_weights(bad_key):
    model = MiniMaxH3Transformer(_tiny_config())
    weights = _build(["--network_module", "networks.loha"], model).state_dict()
    name = next(iter(weights)).split(".")[0]
    weights[name + "." + bad_key] = torch.tensor(float("nan"))
    with pytest.raises(ValueError, match="LoHa"):
        lora_minimax_h3.create_arch_network_from_weights(1, weights, unet=model)


def test_loha_merge_rejects_short_second_product():
    weights = {
        "proj.hada_w1_a": torch.ones(512, 4),
        "proj.hada_w1_b": torch.ones(4, 8),
        "proj.hada_w2_a": torch.ones(256, 4),
        "proj.hada_w2_b": torch.ones(4, 8),
    }
    with pytest.raises(ValueError, match="LoHa projection shape"):
        loha.merge_weights_to_tensor(torch.zeros(512, 8), "proj", weights, set(weights), 1.0, torch.device("cpu"))
