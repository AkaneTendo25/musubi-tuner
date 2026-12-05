"""Regression tests for opt-in chunk-recomputed backward in MiniMaxH3FeedForward."""

from __future__ import annotations

import copy
import functools

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from musubi_tuner.minimax_h3.model import MiniMaxH3FeedForward
from musubi_tuner.networks.lora import LoRAModule


def test_ffn_chunk_recompute_full_ft_parity_grad_accum_and_single_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MUSUBI_TUNER_H3_SWIGLU_CHUNK_RECOMPUTE", raising=False)
    torch.manual_seed(0)
    ref = MiniMaxH3FeedForward(32, 64)
    cand = copy.deepcopy(ref)
    cand.chunk_rows = 7
    cand.chunk_recompute = True

    hook_calls = {"fc1": 0, "fc2": 0}
    cand.fc1.weight.register_post_accumulate_grad_hook(lambda _p: hook_calls.__setitem__("fc1", hook_calls["fc1"] + 1))
    cand.fc2.weight.register_post_accumulate_grad_hook(lambda _p: hook_calls.__setitem__("fc2", hook_calls["fc2"] + 1))

    # Pre-seed .grad to verify accumulation onto existing gradients works identically.
    seed_g1 = torch.randn_like(ref.fc1.weight)
    seed_g2 = torch.randn_like(ref.fc2.weight)
    ref.fc1.weight.grad = seed_g1.clone()
    ref.fc2.weight.grad = seed_g2.clone()
    cand.fc1.weight.grad = seed_g1.clone()
    cand.fc2.weight.grad = seed_g2.clone()

    x_ref = torch.randn(2, 23, 32, requires_grad=True)
    x_cand = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(2, 23, 32)

    y_ref = ref(x_ref)
    y_cand = cand(x_cand)
    y_ref.backward(grad_out)
    y_cand.backward(grad_out)

    torch.testing.assert_close(y_cand, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_cand.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cand.fc1.weight.grad, ref.fc1.weight.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cand.fc2.weight.grad, ref.fc2.weight.grad, atol=1e-5, rtol=1e-5)
    assert hook_calls == {"fc1": 1, "fc2": 1}


def test_ffn_chunk_recompute_stacked_lora_unused_adapter_and_outer_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(17)
    ref = MiniMaxH3FeedForward(32, 64)
    for p in ref.parameters():
        p.requires_grad_(False)
    cand = copy.deepcopy(ref)
    cand.chunk_rows = 6

    def attach_stacked_loras(mlp: MiniMaxH3FeedForward) -> tuple[list[LoRAModule], LoRAModule]:
        active = [
            LoRAModule("l1_a", mlp.fc1, multiplier=0.75, lora_dim=4, alpha=4.0),
            LoRAModule("l1_b", mlp.fc1, multiplier=1.25, lora_dim=8, alpha=4.0),
            LoRAModule("l2_a", mlp.fc2, multiplier=0.5, lora_dim=6, alpha=6.0),
        ]
        unused = LoRAModule("l2_unused", mlp.fc2, multiplier=1.0, lora_dim=4, alpha=4.0)
        for mod in active:
            nn.init.normal_(mod.lora_up.weight, std=0.05)
            mod.apply_to()
        nn.init.normal_(unused.lora_up.weight, std=0.05)
        # Attach a bypassed adapter wrapper whose closure references `unused` so the collector
        # sees its parameters even though forward short-circuits around them.
        inner_fc2 = mlp.fc2.forward

        def bypassed_fc2(inp: torch.Tensor) -> torch.Tensor:
            if False:  # pragma: no cover - keeps `unused` referenced in closure
                return unused.forward(inp)
            return inner_fc2(inp)

        mlp.fc2.forward = bypassed_fc2
        return active, unused

    torch.manual_seed(23)
    ref_loras, ref_unused = attach_stacked_loras(ref)
    torch.manual_seed(23)
    cand_loras, cand_unused = attach_stacked_loras(cand)

    hook_counts = [0] * (len(cand_loras) * 2)
    for idx, mod in enumerate(cand_loras):
        mod.lora_down.weight.register_post_accumulate_grad_hook(
            lambda _p, i=idx * 2: hook_counts.__setitem__(i, hook_counts[i] + 1)
        )
        mod.lora_up.weight.register_post_accumulate_grad_hook(
            lambda _p, i=idx * 2 + 1: hook_counts.__setitem__(i, hook_counts[i] + 1)
        )

    unused_hooks = {"down": 0, "up": 0}
    cand_unused.lora_down.weight.register_post_accumulate_grad_hook(
        lambda _p: unused_hooks.__setitem__("down", unused_hooks["down"] + 1)
    )
    cand_unused.lora_up.weight.register_post_accumulate_grad_hook(lambda _p: unused_hooks.__setitem__("up", unused_hooks["up"] + 1))

    x_ref = torch.randn(1, 19, 32, requires_grad=True)
    x_cand = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(1, 19, 32)

    monkeypatch.delenv("MUSUBI_TUNER_H3_SWIGLU_CHUNK_RECOMPUTE", raising=False)
    y_ref = torch.utils.checkpoint.checkpoint(lambda inp: ref(inp), x_ref, use_reentrant=False)
    y_ref.backward(grad_out)

    monkeypatch.setenv("MUSUBI_TUNER_H3_SWIGLU_CHUNK_RECOMPUTE", "1")
    y_cand = torch.utils.checkpoint.checkpoint(lambda inp: cand(inp), x_cand, use_reentrant=False)
    y_cand.backward(grad_out)

    torch.testing.assert_close(y_cand, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_cand.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for ref_m, cand_m in zip(ref_loras, cand_loras):
        torch.testing.assert_close(cand_m.lora_down.weight.grad, ref_m.lora_down.weight.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cand_m.lora_up.weight.grad, ref_m.lora_up.weight.grad, atol=1e-5, rtol=1e-5)
    assert all(c == 1 for c in hook_counts), f"expected each active grad hook once, got {hook_counts}"
    assert ref_unused.lora_down.weight.grad is None and ref_unused.lora_up.weight.grad is None
    assert cand_unused.lora_down.weight.grad is None and cand_unused.lora_up.weight.grad is None
    assert unused_hooks == {"down": 0, "up": 0}


def test_ffn_chunk_recompute_partial_and_closure_container_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(55)
    ref = MiniMaxH3FeedForward(16, 32)
    for p in ref.parameters():
        p.requires_grad_(False)
    cand = copy.deepcopy(ref)
    cand.chunk_rows = 5
    cand.chunk_recompute = True

    def wrap_adapters(mlp: MiniMaxH3FeedForward) -> tuple[nn.Parameter, nn.Parameter]:
        base_fc1 = mlp.fc1.forward
        base_fc2 = mlp.fc2.forward
        partial_bias = nn.Parameter(torch.randn(64) * 0.1)
        container = {"bias": nn.Parameter(torch.randn(16) * 0.1)}

        def fc1_with_partial(x: torch.Tensor, *, extra: nn.Parameter) -> torch.Tensor:
            return base_fc1(x) + extra

        def fc2_with_closure_dict(x: torch.Tensor) -> torch.Tensor:
            return base_fc2(x) + container["bias"]

        mlp.fc1.forward = functools.partial(fc1_with_partial, extra=partial_bias)
        mlp.fc2.forward = fc2_with_closure_dict
        return partial_bias, container["bias"]

    torch.manual_seed(61)
    ref_p1, ref_p2 = wrap_adapters(ref)
    torch.manual_seed(61)
    cand_p1, cand_p2 = wrap_adapters(cand)

    # Frozen input and frozen base weights: only partial/closure-dict adapters require grad.
    x = torch.randn(1, 13, 16, requires_grad=False)
    grad_out = torch.randn(1, 13, 16)

    ref(x).backward(grad_out)
    cand(x).backward(grad_out)

    assert cand_p1.grad is not None and cand_p2.grad is not None
    torch.testing.assert_close(cand_p1.grad, ref_p1.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cand_p2.grad, ref_p2.grad, atol=1e-5, rtol=1e-5)


def test_ffn_chunk_recompute_shared_autocast_scope_does_not_sever_weight_grads() -> None:
    torch.manual_seed(77)
    ref = MiniMaxH3FeedForward(16, 32)
    cand = copy.deepcopy(ref)
    cand.chunk_rows = 5
    cand.chunk_recompute = True

    x_ref = torch.randn(1, 11, 16, requires_grad=True)
    x_cand = x_ref.detach().clone().requires_grad_(True)
    x_extra = torch.randn(1, 4, 16)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, cache_enabled=True):
        # Run MLP first, then reuse fc1.weight in the SAME autocast scope to catch detached cast caching.
        y_ref = ref(x_ref).float().sum() + F.linear(x_extra, ref.fc1.weight).float().sum()
        y_cand = cand(x_cand).float().sum() + F.linear(x_extra, cand.fc1.weight).float().sum()

    y_ref.backward()
    y_cand.backward()

    assert cand.fc1.weight.grad is not None and cand.fc2.weight.grad is not None
    torch.testing.assert_close(cand.fc1.weight.grad, ref.fc1.weight.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(cand.fc2.weight.grad, ref.fc2.weight.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(x_cand.grad, x_ref.grad, atol=5e-2, rtol=5e-2)


def test_ffn_chunk_recompute_preserves_dropout_rng_and_validates_env(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(31)
    ref = MiniMaxH3FeedForward(32, 64)
    for p in ref.parameters():
        p.requires_grad_(False)
    cand = copy.deepcopy(ref)
    ref.chunk_rows = 5
    cand.chunk_rows = 5

    torch.manual_seed(41)
    ref_lora = LoRAModule("l1", ref.fc1, multiplier=1.0, lora_dim=4, alpha=4.0, dropout=0.35)
    nn.init.normal_(ref_lora.lora_up.weight, std=0.05)
    ref_lora.apply_to()

    torch.manual_seed(41)
    cand_lora = LoRAModule("l1", cand.fc1, multiplier=1.0, lora_dim=4, alpha=4.0, dropout=0.35)
    nn.init.normal_(cand_lora.lora_up.weight, std=0.05)
    cand_lora.apply_to()

    x_ref = torch.randn(1, 13, 32, requires_grad=True)
    x_cand = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(1, 13, 32)

    monkeypatch.delenv("MUSUBI_TUNER_H3_SWIGLU_CHUNK_RECOMPUTE", raising=False)
    torch.manual_seed(99)
    y_ref = ref(x_ref)
    rng_after_ref_fwd = torch.random.get_rng_state()
    y_ref.backward(grad_out)

    monkeypatch.setenv("MUSUBI_TUNER_H3_SWIGLU_CHUNK_RECOMPUTE", "1")
    torch.manual_seed(99)
    y_cand = cand(x_cand)
    rng_after_cand_fwd = torch.random.get_rng_state()
    y_cand.backward(grad_out)
    rng_after_cand_bwd = torch.random.get_rng_state()

    assert torch.equal(rng_after_cand_fwd, rng_after_ref_fwd)
    assert torch.equal(rng_after_cand_bwd, rng_after_cand_fwd)
    torch.testing.assert_close(y_cand, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_cand.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cand_lora.lora_down.weight.grad, ref_lora.lora_down.weight.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cand_lora.lora_up.weight.grad, ref_lora.lora_up.weight.grad, atol=1e-5, rtol=1e-5)

    monkeypatch.setenv("MUSUBI_TUNER_H3_SWIGLU_CHUNK_RECOMPUTE", "invalid")
    with pytest.raises(ValueError, match="MUSUBI_TUNER_H3_SWIGLU_CHUNK_RECOMPUTE"):
        cand(x_cand)
