"""CPU regressions for H3 adapter updates and kernel dispatch."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from musubi_tuner.minimax_h3 import model, triton_kernels as kernels
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer
from musubi_tuner.networks.lora import LoRAModule, LoRANetwork


class _Network(nn.Module):
    apply_max_norm_regularization = LoRANetwork.apply_max_norm_regularization

    def __init__(self, dtype=torch.float32, alpha=3):
        super().__init__()
        base = nn.Linear(17, 13, bias=False, dtype=torch.bfloat16)
        self.adapter = LoRAModule("adapter", base, multiplier=1.0, lora_dim=3, alpha=alpha)
        self.adapter.apply_to()
        self.adapter.to(dtype)
        self.unet_loras = [self.adapter]
        self.text_encoder_loras = []


_ACCELERATOR = SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda net: net)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_teacher_updates_live_storage_without_snapshot_or_load(dtype):
    student, teacher = _Network(dtype), _Network()
    trainer = MiniMaxH3NetworkTrainer()
    trainer._privileged_teacher_ema_network = teacher
    trainer._bind_privileged_teacher_state(teacher.state_dict())
    trainer._privileged_teacher_ema_trainable_keys = tuple(dict(student.named_parameters()))
    student.snapshot_weights = Mock(side_effect=AssertionError)
    teacher.load_state_dict = Mock(side_effect=AssertionError)
    args = SimpleNamespace(h3_teacher_ema_decay=0.75)
    expected = {key: value.clone() for key, value in teacher.state_dict().items()}
    for step in range(2):
        for name, parameter in student.named_parameters():
            with torch.no_grad():
                parameter.fill_(step + 1.25)
            expected[name] = expected[name] * 0.75 + parameter.detach().float() * 0.25
        trainer._update_privileged_teacher_ema(args, _ACCELERATOR, student, step)
        for key, value in teacher.state_dict().items():
            assert torch.equal(value, expected[key])
            assert trainer._privileged_teacher_ema_weights[key].data_ptr() == value.data_ptr()
    restored = _Network()
    restored.load_state_dict(teacher.state_dict())
    torch.testing.assert_close(restored.state_dict(), expected)


def test_fused_coverage_preserves_master_dtype(caplog, monkeypatch):
    net = _Network()
    with caplog.at_level(logging.WARNING):
        assert MiniMaxH3NetworkTrainer._enable_lora_fused_bf16(net) == (0, 1)
    assert "0% coverage" in caplog.text and "FP32" in caplog.text
    assert net.adapter.lora_down.weight.dtype == torch.float32
    net.bfloat16()
    assert MiniMaxH3NetworkTrainer._enable_lora_fused_bf16(net) == (1, 1)
    assert net.adapter.lora_fused_bf16_hits == 0
    fused = Mock(return_value=torch.zeros(1))
    monkeypatch.setattr("musubi_tuner.networks.lora._FusedLoraLinearBF16.apply", fused)
    net.adapter._lora_forward(SimpleNamespace(is_cuda=True, dtype=torch.bfloat16))
    fused.assert_called_once()
    assert MiniMaxH3NetworkTrainer()._adapter_stat_metrics(_ACCELERATOR, net)["h3/adapter/fused_bf16_hits"] == 1


@pytest.mark.parametrize("alpha,deficient", [(3, False), (3, True), (0.25, False), (9, False)])
def test_linear_gram_stats_and_clipping(monkeypatch, alpha, deficient):
    torch.manual_seed(47)
    net = _Network(alpha=alpha)
    up, down = net.adapter.lora_up.weight, net.adapter.lora_down.weight
    with torch.no_grad():
        up.normal_()
        if deficient:
            down[1].copy_(down[0])
    before_up, before_down = up.detach().clone(), down.detach().clone()
    norm = torch.linalg.norm((alpha / 3) * (before_up @ before_down))
    limit = 1.0
    ratio = (limit / norm).clamp(max=1)
    matmul = torch.Tensor.__matmul__

    def guarded(left, right):
        assert (left.shape[0], right.shape[-1]) != (13, 17)
        return matmul(left, right)

    monkeypatch.setattr(torch.Tensor, "__matmul__", guarded)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        metrics = MiniMaxH3NetworkTrainer()._adapter_stat_metrics(_ACCELERATOR, net)
        count, mean, maximum = net.apply_max_norm_regularization(limit, "cpu")
    assert metrics["h3/adapter/delta_norm"] == pytest.approx(norm.item(), rel=1e-5)
    assert count == int(norm > limit)
    assert (mean, maximum) == pytest.approx([min(norm.item(), limit)] * 2, rel=1e-5)
    torch.testing.assert_close(up, before_up * ratio.sqrt(), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(down, before_down * ratio.sqrt(), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("maximum", [33, 34, 35])
def test_sparse_fixed_width_mask_and_reuse(maximum):
    indices = torch.full((1, 2, 48), -1, dtype=torch.int32)
    indices[0, 0, :maximum] = torch.arange(maximum)
    indices[0, 1, :2] = torch.tensor([2, 5])
    weights = (indices >= 0).float()
    plan = kernels._SparseRoutes.for_tensors(indices, weights, 48, True)
    assert plan is kernels._SparseRoutes.for_tensors(indices, weights, 48, True)
    assert [bucket[-1] for bucket in plan.buckets] == [16, 64]
    for heads, queries, selected, values, width in plan.buckets:
        assert selected.shape == values.shape == (1, width)
        original = indices[heads.long(), queries.long()]
        assert torch.equal(selected[selected >= 0], original[original >= 0])
        assert torch.equal(values, (selected >= 0).float())
    weights.mul_(2)
    updated = kernels._SparseRoutes.for_tensors(indices, weights, 48, True)
    assert plan is not updated
    indices[0, 0, 0] = -1
    assert updated is not kernels._SparseRoutes.for_tensors(indices, weights, 48, True)


@pytest.mark.parametrize("trainable", [None, 0, 1, 2])
def test_indexed_priority_depends_on_actual_grad_eligibility(monkeypatch, trainable):
    monkeypatch.setattr(kernels, "HAS_TRITON", True)
    hidden = torch.empty(1, 3, 8, device="meta", dtype=torch.bfloat16)
    tensors = [hidden.new_empty(shape, requires_grad=i == trainable) for i, shape in enumerate([(8,), (2, 8), (2, 8)])]
    indices = torch.zeros(3, dtype=torch.long, device="meta")
    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: torch.device("cuda")))
    assert model._use_native_residual_boundary(True, True, indices, *tensors, hidden) is (trainable is not None)
    assert model._use_native_residual_boundary(True, True, indices, *tensors, hidden.float())


def test_sparse_masked_prefix_and_inverted_table():
    indices = torch.full((1, 2, 33), -1, dtype=torch.int32)
    indices[0, 0, 32] = 2
    indices[0, 1, 0] = 2
    weights = (indices >= 0).float()
    weights[0, 1, 0] = 0.25
    buckets = list(kernels._route_count_buckets(indices))
    assert buckets[-1][2][0, 32] == 2
    heads, keys, queries, incoming, counts = kernels._invert_block_routes(indices, weights, 3)
    assert (heads.tolist(), keys.tolist(), counts.tolist()) == ([0], [2], [2])
    assert queries.tolist() == [[0, 1] + [-1] * 14]
    assert incoming.tolist() == [[1, 0.25] + [0] * 14]


def test_linear_lora_norm_handles_gram_cancellation_and_clips():
    from musubi_tuner.networks.lora import linear_lora_norm_sq

    class _TinyNet(nn.Module):
        apply_max_norm_regularization = LoRANetwork.apply_max_norm_regularization

        def __init__(self):
            super().__init__()
            base = nn.Linear(1, 1, bias=False)
            self.adapter = LoRAModule("adapter", base, multiplier=1.0, lora_dim=2, alpha=2)
            self.unet_loras = [self.adapter]
            self.text_encoder_loras = []

    net = _TinyNet()
    with torch.no_grad():
        net.adapter.lora_up.weight.copy_(torch.tensor([[1.0, 1.0]]))
        net.adapter.lora_down.weight.copy_(torch.tensor([[1.0], [-1.0 + 2**-13]]))
    expected = 2**-13
    assert linear_lora_norm_sq(net.adapter.lora_up.weight, net.adapter.lora_down.weight).sqrt().item() == pytest.approx(
        expected, rel=1e-5
    )
    limit = 2**-14
    count, mean, maximum = net.apply_max_norm_regularization(limit, "cpu")
    assert count == 1
    assert (mean, maximum) == pytest.approx([limit, limit], rel=1e-5)
    clipped_norm = (net.adapter.lora_up.weight @ net.adapter.lora_down.weight).norm().item()
    assert clipped_norm == pytest.approx(limit, rel=1e-3)


def test_lora_load_state_dict_normalizes_zero_alpha_to_rank():
    base = nn.Linear(4, 4, bias=False)
    module = LoRAModule("adapter", base, multiplier=1.0, lora_dim=4, alpha=2)
    assert module.scale == pytest.approx(0.5)
    sd = dict(module.state_dict())
    sd["alpha"] = torch.tensor(0.0)
    module.load_state_dict(sd)
    assert module.scale == pytest.approx(1.0)
    assert module.alpha.item() == pytest.approx(4.0)
