import copy
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import Adafactor

from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer
from musubi_tuner.modules import adafactor_fused as fused
from musubi_tuner.training.h3_dense_state import install_adafactor_state_restore


def optimizer(params, branchless=True, **kwargs):
    opt = Adafactor(params, lr=0.05, relative_step=False, scale_parameter=False, **kwargs)
    fused.patch_adafactor_fused(opt)
    opt._h3_force_branchless_guard = branchless
    return opt


def test_fused_stock_fused_resume():
    p = torch.nn.Parameter(torch.ones(2, 3))
    p.grad = torch.ones_like(p)
    first = optimizer([p])
    for _ in range(3):
        first.step()
    live = first.state[p]
    step = live["_h3_step_device"]
    seed = live["_h3_triton_sr_seed_device"] = torch.tensor(37)
    saved = first.state_dict()
    assert live["_h3_step_device"] is step and live["_h3_triton_sr_seed_device"] is seed
    entry = saved["state"][0]
    assert entry["step"] == 3 and entry["triton_sr_seed"] == 37
    assert "_h3_step_device" not in entry and "_h3_triton_sr_seed_device" not in entry

    stock = Adafactor([p], lr=0.05, relative_step=False, scale_parameter=False)
    accelerator = SimpleNamespace(
        _optimizers=[stock],
        load_state=lambda _: stock.load_state_dict(saved),
        is_main_process=False,
    )
    MiniMaxH3NetworkTrainer()._load_resume_state(accelerator, SimpleNamespace(), "checkpoint")
    assert stock._h3_state_restore
    for _ in range(2):
        stock.step()
    saved = stock.state_dict()
    assert saved["state"][0]["step"] == 5
    resumed = optimizer([p])
    resumed.load_state_dict(saved)
    assert resumed.state[p]["step"] == 5 and resumed.state[p]["triton_sr_seed"] == 37
    resumed.step()
    assert resumed.state[p]["_h3_step_device"] == 6


def test_wrapped_fused_optimizer():
    from accelerate import Accelerator

    accelerator = Accelerator(cpu=True)
    p = torch.nn.Parameter(torch.ones(3))
    raw = Adafactor([p], lr=0.05, relative_step=False, scale_parameter=False)
    wrapped = accelerator.prepare(raw)
    original = wrapped.step
    fused.patch_adafactor_fused(wrapped)
    assert wrapped.step == original and wrapped.step_param.__self__ is raw
    raw._h3_force_branchless_guard = True
    p.grad = torch.ones_like(p)
    wrapped.step()
    saved = wrapped.state_dict()
    assert saved["state"][0]["step"] == 1
    assert "_h3_step_device" not in saved["state"][0]
    saved["state"][0]["_h3_step_device"] = torch.tensor(1)
    wrapped.load_state_dict(saved)
    assert "_h3_step_device" not in raw.state[p]
    accelerator.free_memory()


def test_standalone_skip():
    opt = SimpleNamespace()
    fused.record_nonfinite_skip(opt, "weight")
    assert opt._h3_step_failed_param_names == ["weight"]


def test_resume_resident_and_rebound_counters():
    params = [torch.nn.Parameter(torch.ones(2, 3)) for _ in range(2)]
    opt = optimizer(params)

    def advance(opt, params, i):
        for j, p in enumerate(params):
            p.grad = torch.arange(6.0).reshape_as(p) + i + j
        opt.step()

    for i in range(3):
        advance(opt, params, i)
    saved = copy.deepcopy(opt.state_dict())
    assert all(state["step"] == 3 for state in saved["state"].values())
    resumed = [torch.nn.Parameter(p.detach().clone()) for p in params]
    restored = optimizer(resumed)
    install_adafactor_state_restore(restored)
    restored.load_state_dict(saved)
    # Let the host mirror fall behind again before swapping one parameter.
    for i in (3, 4):
        if i == 4:
            state = restored.state[resumed[1]]
            assert state["step"] == 3
            state["_h3_step_device"] = state["_h3_step_device"].int().reshape(1)
        advance(opt, params, i)
        advance(restored, resumed, i)

    for original, loaded in zip(params, resumed):
        assert torch.equal(original, loaded)
        a, b = opt.state[original], restored.state[loaded]
        for key in ("exp_avg_sq_row", "exp_avg_sq_col", "_h3_step_device"):
            assert torch.equal(a[key], b[key])
        step = b["_h3_step_device"]
        assert step.shape == () and step.dtype == torch.int64 and step == 5
        assert torch.equal(1 - step.float().pow(-0.8), 1 - torch.tensor(5.0).pow(-0.8))


@pytest.mark.parametrize("key", ["step", "triton_sr_seed"])
def test_device_mismatch_preserves_live_counter_without_scalar_read(key, monkeypatch):
    state = {key: 2, f"_h3_{key}_device": torch.tensor(5)}
    # CPU tensors report an unindexed device even when targeting cpu:0.
    target = torch.device("cpu:0")
    assert state[f"_h3_{key}_device"].device != target
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", Mock(side_effect=AssertionError("unexpected scalar read")))
        value = fused.canonical_counter(state, key, device=target, live=True)
    assert value == 5


def test_branchless_relative_step_has_no_host_scalar_read(monkeypatch):
    p = torch.nn.Parameter(torch.ones(2, 3))
    opt = Adafactor([p], warmup_init=True)
    fused.patch_adafactor_fused(opt)
    opt._h3_force_branchless_guard = True
    p.grad = torch.ones_like(p)
    with monkeypatch.context() as patch:
        for method in ("item", "__bool__", "tolist"):
            patch.setattr(torch.Tensor, method, Mock(side_effect=AssertionError("unexpected scalar read")))
        opt.step()
        p.grad.fill_(2.0**64)
        opt.step()
    assert opt.state[p]["_h3_step_device"] == 1
    assert fused.check_step_nonfinite_failure(opt) == (True, 1, [])


@pytest.mark.parametrize("host,device", [(0, 7), (7, None), (7, 0), (7, 7)])
@pytest.mark.parametrize("key", ["step", "triton_sr_seed"])
def test_restore_legacy_counter(host, device, key):
    p = torch.nn.Parameter(torch.ones(3))
    opt = optimizer([p])
    saved = opt.state_dict()
    state = saved["state"][0] = {key: host}
    if device is not None:
        state[f"_h3_{key}_device"] = torch.tensor([device], dtype=torch.int32)
    opt.load_state_dict(saved)
    assert f"_h3_{key}_device" not in opt.state[p]
    assert opt.state[p][key] == 7
    assert fused.canonical_counter(opt.state[p], key, device=p.device, live=True) == 7


@pytest.mark.parametrize("value", [torch.tensor(9), torch.tensor(-1), torch.ones(2, dtype=torch.long), torch.tensor(7.0), 7])
@pytest.mark.parametrize("key", ["step", "triton_sr_seed"])
def test_invalid_checkpoint_counter(key, value):
    p = torch.nn.Parameter(torch.ones(3))
    opt = optimizer([p])
    saved = opt.state_dict()
    saved["state"][0] = {key: 7, f"_h3_{key}_device": value}
    with pytest.raises(ValueError, match=key):
        opt.load_state_dict(saved)


@pytest.mark.parametrize("branchless", [False, True])
@pytest.mark.parametrize("shape", [(3,), (2, 3)])
@pytest.mark.parametrize("beta1", [None, 0.9])
def test_finite_gradient_square_overflow(branchless, shape, beta1):
    p = torch.nn.Parameter(torch.ones(shape, dtype=torch.bfloat16))
    opt = optimizer([p], branchless, beta1=beta1, weight_decay=0.1)
    p.grad = torch.ones_like(p)
    opt.step()
    before = copy.deepcopy(opt.state[p])
    weight = p.detach().clone()
    p.grad.fill_(2.0**64)
    assert torch.isfinite(p.grad).all() and torch.isinf(p.grad.float().square()).all()
    opt.step()
    assert torch.equal(weight, p)
    torch.testing.assert_close(opt.state[p], before, atol=0, rtol=0)
    assert fused.check_step_nonfinite_failure(opt) == (True, 1, [])
    fused.reset_step_nonfinite_state(opt)
    assert fused.check_step_nonfinite_failure(opt) == (False, 0, [])
    assert fused.nonfinite_grad_skip_count(opt) == 1


@pytest.mark.parametrize("branchless", [False, True])
def test_cast_overflow(branchless):
    p = torch.nn.Parameter(torch.zeros(3, dtype=torch.float16))
    opt = optimizer([p], branchless)
    opt.param_groups[0]["lr"] = 1e5
    p.grad = torch.ones_like(p)
    opt.step()
    assert torch.equal(p, torch.zeros_like(p))
    assert fused.check_step_nonfinite_failure(opt)[:2] == (True, 1)


@pytest.mark.parametrize("branchless", [False, True])
@pytest.mark.parametrize("failure", ["gradient", "loss", "overflow", "remaining", None])
def test_post_accumulate_publication_gate(branchless, failure):
    good, bad = [torch.nn.Parameter(torch.ones(3)) for _ in range(2)]
    trainer = MiniMaxH3NetworkTrainer()
    trainer._h3_nan_guard_enabled = trainer._h3_force_deferred_nan_guard = True
    args = SimpleNamespace(fused_backward_pass=True)
    accelerator = SimpleNamespace(num_processes=1, sync_gradients=True, optimizer_step_was_skipped=False)
    opt = optimizer([good, bad], branchless)
    trainer._install_fused_optimizer(args, accelerator, opt)
    scheduler, save, trainer.on_post_optimizer_step = Mock(), Mock(), Mock()
    global_step = 0

    def run():
        nonlocal global_step
        loss = good.sum() + bad.sum()
        if failure == "loss":
            loss = loss * float("nan")
        if failure in ("gradient", "overflow"):
            bad.register_hook(lambda grad: torch.full_like(grad, float("inf") if failure == "gradient" else 2.0**64))
        trainer._guard_loss_before_backward(accelerator, loss, context="in backward_loss")
        loss.backward()
        assert good.grad is bad.grad is None
        if failure == "remaining":
            bad.grad = torch.full_like(bad, float("nan"))
        trainer._run_optimizer_step(args, accelerator, None, None, opt, scheduler, None, global_step, skip=False)
        global_step += 1
        save()

    if failure:
        error = FloatingPointError if failure == "loss" else RuntimeError
        with pytest.raises(error, match="training loss" if failure == "loss" else "non-finite parameter update.*Skipped 1"):
            run()
        assert global_step == 0
        save.assert_not_called()
        scheduler.step.assert_not_called()
        trainer.on_post_optimizer_step.assert_not_called()
        assert good.grad is bad.grad is None
        assert fused.nonfinite_grad_skip_count(opt) == (2 if failure == "loss" else 1)
    else:
        run()
        scheduler.step.assert_called_once()
        trainer.on_post_optimizer_step.assert_called_once()
        assert global_step == 1
    assert fused.check_step_nonfinite_failure(opt) == (False, 0, [])


@pytest.fixture
def triton_cpu(monkeypatch):
    triton = ModuleType("triton")
    triton.language = ModuleType("triton.language")
    triton.jit = lambda fn: fn
    triton.cdiv = lambda a, b: (a + b - 1) // b
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", triton.language)
    path = Path(fused.__file__).with_name("adafactor_triton.py")
    spec = importlib.util.spec_from_file_location("_cpu_adafactor_triton", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._supports_triton_step = lambda *args: True
    return module


@pytest.mark.parametrize("failure", ["row_flag", "row_sum", "moment", "update_sq", "apply"])
def test_triton_commit_and_seed(triton_cpu, failure):
    module = triton_cpu
    p = torch.nn.Parameter(torch.ones(2, 3, dtype=torch.bfloat16))
    p.grad = torch.ones_like(p)
    opt = optimizer([p])
    module.patch_adafactor_triton(opt)
    reject = False

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                if self.name == "row":
                    args[1].fill_(float("inf") if reject and failure == "row_sum" else 3)
                    args[2].fill_(2)
                    if reject and failure == "row_flag":
                        args[3].fill_(1)
                elif self.name == "update" and reject and failure == "update_sq":
                    args[3].fill_(float("inf"))
                elif self.name == "apply" and reject and failure == "apply":
                    args[5].fill_(1)

            return launch

    module._row_col_sum_sq = Kernel("row")
    module._update_sum_sq = Kernel("update")
    module._apply_update = Kernel("apply")
    opt.step()
    state = opt.state[p]
    seed_key = "_h3_triton_sr_seed_device"
    seed = int(state[seed_key])
    assert seed == (2654435761 + 1) & 0x7FFFFFFF
    state[seed_key] = state[seed_key].int().reshape(1)
    state["RMS"] = 2.5 if failure == "moment" else torch.tensor(2.5)
    before = copy.deepcopy(state)
    reject = True
    if failure == "moment":
        opt.param_groups[0]["eps"] = (1e40, 1e-3)
    opt.step()
    for key in ("exp_avg_sq_row", "exp_avg_sq_col", "_h3_step_device"):
        assert torch.equal(state[key], before[key])
    assert torch.equal(state["RMS"], torch.tensor(2.5))
    assert state[seed_key] == seed and state[seed_key].shape == ()
    assert fused.check_step_nonfinite_failure(opt) == (True, 1, [])
    assert opt.state_dict()["state"][0]["triton_sr_seed"] == seed
    reject = False
    opt.param_groups[0]["eps"] = (1e-30, 1e-3)
    opt.step()
    assert state["RMS"] == 0
    assert state[seed_key] == seed + 1
    assert opt.state_dict()["state"][0]["triton_sr_seed"] == seed + 1
    opt._h3_nonfinite_grad_guard = False
    opt.step()
    assert state["triton_sr_seed"] == seed + 2 and seed_key not in state
