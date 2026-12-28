"""CPU checks for activation residency, gradient clipping and kernel dispatch."""

from importlib.util import module_from_spec
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from musubi_tuner.minimax_h3 import mxfp8_attention as mx, tma_qkv_dw as tma
from musubi_tuner.minimax_h3.activation_offload import ReusableActivationOffloader
from musubi_tuner.minimax_h3.va_judger_runtime import VAJudgerRuntime
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser
from test_h3_adafactor_audit_hardening import optimizer, triton_cpu as triton_cpu
from test_minimax_h3_activation_offload import _CPUStream, cpu_offloader as cpu_offloader


@pytest.fixture
def pool(cpu_offloader, monkeypatch):
    with monkeypatch.context() as init:
        init.setattr(torch.cuda, "is_available", lambda: True)
        init.setattr(torch.cuda, "Stream", _CPUStream)
        return ReusableActivationOffloader(max_pinned_bytes=32)


def save(pool, block, size=4):
    pool.begin_forward()
    x = torch.arange(size, dtype=torch.float32, requires_grad=True)
    with pool.context(block):
        result = x.square()
    assert pool.current_pinned_bytes == pool.pooled_bytes <= 32
    assert pool.pooled_bytes == sum(s.storage.nbytes for slots in pool._pool.values() for s in slots)
    return x, result


def test_lru_and_pending_reads(pool):
    for block in (0, 1, 0):
        x, y = save(pool, block)
        y.sum().backward()
        pool._pool[(block, 0, x.dtype, False)][0].last_read.query = lambda: True
    save(pool, 2)
    assert {key[0] for key in pool._pool} == {0, 2}
    pool._pool[(0, 0, x.dtype, False)][0].last_read.query = lambda: False
    save(pool, 3)
    assert {key[0] for key in pool._pool} == {0, 3}
    assert pool.pool_stats() == dict(current_pinned_bytes=32, peak_pinned_bytes=32, evictions=2, oversized_fallbacks=0)
    pool._pool[(0, 0, x.dtype, False)][0].last_read.query = lambda: True
    pool.set_offload_dtype("fp8_e4m3")
    assert pool.current_pinned_bytes == 0 and pool.peak_pinned_bytes == 32


def test_oversized_request_preserves_idle_pool(pool):
    x, y = save(pool, 0)
    y.sum().backward()
    key = (0, 0, x.dtype, False)
    slot = pool._pool[key][0]
    slot.last_read.query = lambda: True
    save(pool, 1, 16)
    assert pool.oversized_fallbacks == 1 and pool.evictions == 0
    assert pool._pool[key][0] is slot


def test_live_saves_and_pageable_replay(pool, monkeypatch):
    flags = []
    empty = torch.empty

    def observe(*args, **kwargs):
        if "pin_memory" in kwargs:
            flags.append(kwargs["pin_memory"])
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", observe)
    save(pool, 0, 2)
    first, a = save(pool, 0, 7)
    second, b = save(pool, 0, 5)
    assert flags == [True, True, False]
    assert len(next(iter(pool._pool.values()))) == 1
    assert pool.pool_stats() == dict(current_pinned_bytes=32, peak_pinned_bytes=32, evictions=0, oversized_fallbacks=1)
    (a.sum() + b.sum()).backward()
    assert torch.equal(first.grad, 2 * first) and torch.equal(second.grad, 2 * second)
    # The CPU stream copies synchronously, but its event stub lacks query().
    next(iter(pool._pool.values()))[0].last_read.query = lambda: True
    for size in (1, 11, 3, 32, 7):
        save(pool, size, size)
    assert pool.oversized_fallbacks == 3


def test_error_policy_and_validation(cpu_offloader, monkeypatch):
    for invalid in (False, True, 0, -1, 1.5, "1"):
        with pytest.raises(ValueError, match="max_pinned_bytes"):
            ReusableActivationOffloader(max_pinned_bytes=invalid)
    with pytest.raises(ValueError, match="over_budget_policy"):
        ReusableActivationOffloader(over_budget_policy="ignore")
    with monkeypatch.context() as init:
        init.setattr(torch.cuda, "is_available", lambda: True)
        init.setattr(torch.cuda, "Stream", _CPUStream)
        pool = ReusableActivationOffloader(max_pinned_bytes=8, over_budget_policy="error")
    with pytest.raises(RuntimeError, match="requested 16.*current_pinned_bytes=0.*max_pinned_bytes=8"):
        save(pool, 0)
    assert not pool._pool and pool.oversized_fallbacks == 0


def test_limit_cli():
    parser = create_parser()
    trainer = MiniMaxH3NetworkTrainer()
    flags = ["--sdpa", "--gradient_checkpointing", "--gradient_checkpointing_cpu_offload"]
    option = "--h3_activation_offload_max_pinned_mb"
    with pytest.raises(ValueError, match="requires --h3_reusable_activation_offload"):
        trainer.handle_model_specific_args(parser.parse_args(flags + [option, "1"]))
    flags += ["--h3_reusable_activation_offload", "--h3_activation_offload_growth_mib", "4", option]
    for value in ("0", "-1", "nan", "inf"):
        with pytest.raises(ValueError, match=option):
            trainer.handle_model_specific_args(parser.parse_args(flags + [value]))
    args = parser.parse_args(flags + ["0.5"])
    trainer.handle_model_specific_args(args)
    transformer = Mock()
    transformer.enable_reusable_activation_offload.side_effect = StopIteration
    with pytest.raises(StopIteration):
        trainer.on_transformer_loaded(args, None, transformer)
    transformer.enable_reusable_activation_offload.assert_called_once_with(growth_mib=4, max_pinned_bytes=524288)


def test_overflow_rejects_update_then_recovers(tmp_path):
    runtime = object.__new__(VAJudgerRuntime)
    runtime.network = torch.nn.Linear(2, 1, bias=False)
    runtime.config = SimpleNamespace(max_grad_norm=1.0, output_dir=tmp_path)
    runtime.optimizer = torch.optim.SGD(runtime.network.parameters(), lr=0.1)
    runtime.optimizer.step = Mock(wraps=runtime.optimizer.step)
    runtime.step = runtime.prompt_cursor = 0
    weight = runtime.network.weight
    before = weight.detach().clone()
    old = runtime.old_policy = {"weight": before}
    candidates = [SimpleNamespace(prompt="test", media_path="sample", seed=i) for i in range(2)]
    scores = torch.tensor([[8.0] * 5, [2.0] * 5])
    scale = 1e20
    runtime._candidate_loss = lambda *_: weight.sum() * scale
    with pytest.raises(FloatingPointError, match="gradient norm"):
        runtime.update_group(candidates, scores)
    runtime.optimizer.step.assert_not_called()
    assert runtime.nonfinite_grad_norm_skips == 1
    assert weight.grad is None and torch.equal(weight, before)
    assert runtime.old_policy is old and runtime.step == runtime.prompt_cursor == 0
    metrics = tmp_path / "metrics.jsonl"
    assert not metrics.exists()
    scale = 1.0
    runtime.update_group(candidates, scores)
    assert runtime.step == runtime.prompt_cursor == 1 and not torch.equal(weight, before)
    assert runtime.old_policy is not old and len(metrics.read_text().splitlines()) == 1


def test_adafactor_counts(triton_cpu):
    # Load the original eligibility predicate under the fixture's Triton stubs.
    module = module_from_spec(triton_cpu.__spec__)
    triton_cpu.__spec__.loader.exec_module(module)
    p = torch.nn.Parameter(torch.ones(2, 3, dtype=torch.bfloat16))
    opt = optimizer([p])
    module.patch_adafactor_triton(opt)
    group = opt.param_groups[0]
    module.adafactor_step_param = Mock()
    opt.step()
    p.grad = torch.ones_like(p)
    opt.step()
    for options in ({"beta1": 0.9}, {"relative_step": True}, {"scale_parameter": True}):
        opt.step_param(p, {**group, **options})
    for other in (torch.ones(2, 3), torch.ones(2, 2, 2, dtype=p.dtype)):
        other.grad = torch.ones_like(other)
        opt.step_param(other, group)
    p.grad = torch.ones(3, 2, dtype=p.dtype).t()
    opt.step()
    p.grad = torch.ones_like(p)
    module._triton_step_rejection_reason = lambda *_: None
    module._triton_matrix_step = Mock(return_value=torch.tensor(0))
    opt.step()
    reasons = "no_grad not_cuda first_moment relative_step scale_parameter not_bf16 not_2d non_contiguous_grad".split()
    assert module.triton_step_telemetry(opt, reset=True) == {
        "triton_hits": 1,
        "fallbacks": len(reasons),
        "fallback_reasons": dict.fromkeys(reasons, 1),
    }
    assert module.triton_step_telemetry(opt) == dict(triton_hits=0, fallbacks=0, fallback_reasons={})


def test_tma_sources(monkeypatch):
    tma.tma_dw_telemetry(reset=True)
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    tma.compute_weight_grad(x, x, min_tokens=1)
    tma.compute_weight_grad(x.float(), x.float())
    tma.compute_weight_grad(x, x)
    tma.compute_weight_grad(torch.ones(2, 129, dtype=x.dtype), x, min_tokens=1)
    with monkeypatch.context() as fake:
        fake.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
        for name in ("triton", "_weight_grad", "TensorDescriptor"):
            fake.setattr(tma, name, object())
        fake.setattr(tma, "_is_sm120", lambda _: False)
        tma.compute_weight_grad(x, x, min_tokens=1)
        fake.setattr(tma, "_is_sm120", lambda _: True)
        fake.setattr(tma, "weight_grad", lambda dy, a: dy.t().mm(a))
        assert tma.tma_dw_eligible(x, x, min_tokens=1)
        assert torch.equal(tma.compute_weight_grad(x, x, min_tokens=1), x.t().mm(x))
    w = torch.eye(2)
    for rows in (2, 1808):
        a = torch.ones(rows, 2)
        dx, dw = mx._backward(a, a, w, False, True)
        assert torch.equal(dx, a) and torch.equal(dw, a.t().mm(a))
    monkeypatch.setattr(mx, "_qkv_dw_rejection_reason", lambda *_: None)
    monkeypatch.setattr(tma, "weight_grad", lambda dy, a: dy.t().mm(a))
    mx._backward(w, w, w, False, True)
    mx._backward(w, w, w, False, False)
    stats = tma.tma_dw_telemetry(reset=True)
    assert stats["tma_hits"] == 2 and stats["fallbacks"] == 7
    assert stats["by_source"]["mxfp8_attention"] == dict(
        tma_hits=1, fallbacks=2, fallback_reasons={"below_min_tokens": 1, "shape_mismatch": 1}
    )
    assert stats["by_source"]["compute_weight_grad"]["fallback_reasons"] == dict(
        not_cuda=1, not_bf16=1, below_min_tokens=1, unaligned_output_dim=1, not_sm120=1
    )
    assert stats["fallback_reasons"]["below_min_tokens"] == 2
    assert tma.tma_dw_telemetry()["fallbacks"] == tma.tma_dw_telemetry()["tma_hits"] == 0
