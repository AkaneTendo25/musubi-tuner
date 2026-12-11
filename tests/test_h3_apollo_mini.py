import copy
import io
import math
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import Adafactor

from musubi_tuner.modules import apollo_mini
from musubi_tuner.modules.adafactor_fused import adafactor_step_param
from musubi_tuner.training.h3_dense_state import DenseStateHooks, install_adafactor_state_restore, register_dense_state_hooks


def optimizer_for(*parameters):
    return Adafactor(parameters, lr=0.03, relative_step=False, scale_parameter=False, warmup_init=False)


@pytest.fixture
def cpu_apollo(monkeypatch):
    seeds = []

    def install_fallback(optimizer):
        optimizer._adafactor_triton_parameter_indices = {
            id(parameter): index for index, parameter in enumerate(p for group in optimizer.param_groups for p in group["params"])
        }
        optimizer.step_param = adafactor_step_param.__get__(optimizer)

    fake_triton = SimpleNamespace(
        patch_adafactor_triton=install_fallback,
        _supports_triton_step=lambda parameter, group: parameter.ndim == 2 and parameter.dtype == torch.bfloat16,
    )
    monkeypatch.setitem(sys.modules, "musubi_tuner.modules.adafactor_triton", fake_triton)

    def apply(parameter, gradient, scale, seed):
        seeds.append(seed)
        parameter.copy_((parameter.float() - scale * gradient.float()).to(torch.bfloat16))

    monkeypatch.setattr(apollo_mini, "_apply_scaled_gradient", apply)
    return seeds


def reference_step(gradient, basis, state, lr):
    projected = (gradient @ basis if gradient.shape[0] >= gradient.shape[1] else basis @ gradient).float()
    state["step"] += 1
    state["first"] = 0.9 * state["first"] + 0.1 * projected
    state["second"] = 0.999 * state["second"] + 0.001 * projected.square()
    factor = (state["first"] / (state["second"].sqrt() + 1e-6)).norm() / (projected.norm() + 1e-8)
    scaled_norm = gradient.norm(dtype=torch.float32) * factor
    if "previous_norm" in state:
        limiter = (scaled_norm / (state["previous_norm"] + 1e-8)).clamp_min(1.01) / 1.01
        factor = factor / limiter
        scaled_norm = scaled_norm / limiter
    state["previous_norm"] = scaled_norm
    step = state["step"]
    return lr * math.sqrt(128.0 * (1 - 0.999**step)) / (1 - 0.9**step) * factor


@pytest.mark.parametrize("shape", [(7, 3), (3, 7)])
def test_apollo_matches_rank_one_reference_and_growth_limit(cpu_apollo, shape):
    parameter = torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16))
    optimizer = optimizer_for(parameter)
    apollo_mini.patch_apollo_mini(optimizer)
    generator = torch.Generator().manual_seed(1234)
    basis = torch.randn(min(shape), dtype=torch.bfloat16, generator=generator) / min(shape) ** 0.5
    state = {"step": 0, "first": torch.zeros(max(shape)), "second": torch.zeros(max(shape))}
    expected = parameter.detach().clone()
    generator = torch.Generator().manual_seed(431)
    for magnitude in (1, 200, 0.05, 5):
        gradient = torch.randn(shape, generator=generator).to(torch.bfloat16) * magnitude
        parameter.grad = gradient
        factor = reference_step(gradient, basis, state, optimizer.param_groups[0]["lr"])
        expected = (expected.float() - factor * gradient.float()).to(torch.bfloat16)
        optimizer.step_param(parameter, optimizer.param_groups[0])
        actual = optimizer.state[parameter]
        assert torch.equal(actual["apollo_basis"], basis)
        torch.testing.assert_close(actual["apollo_first"], state["first"], rtol=2e-6, atol=1e-7)
        torch.testing.assert_close(actual["apollo_second"], state["second"], rtol=2e-6, atol=1e-7)
        torch.testing.assert_close(actual["apollo_previous_norm"], state["previous_norm"], rtol=2e-6, atol=1e-7)
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
    assert cpu_apollo == [((2654435761 + step) & 0x7FFFFFFF) for step in range(1, 5)]


@pytest.mark.parametrize("history", [(1,), (0, 1), (1, 0, 1)])
def test_apollo_zero_gradient_preserves_last_positive_norm_without_scalar_reads(cpu_apollo, history):
    from torch.utils._python_dispatch import TorchDispatchMode

    class NoScalarReads(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func != torch.ops.aten._local_scalar_dense.default
            return func(*args, **(kwargs or {}))

    parameter = torch.nn.Parameter(torch.zeros((5, 3), dtype=torch.bfloat16))
    optimizer = optimizer_for(parameter)
    apollo_mini.patch_apollo_mini(optimizer)
    previous = torch.zeros(())
    for magnitude in history:
        before = parameter.detach().clone()
        parameter.grad = torch.full_like(parameter, magnitude)
        with NoScalarReads():
            optimizer.step_param(parameter, optimizer.param_groups[0])
        norm = optimizer.state[parameter]["apollo_previous_norm"]
        if magnitude:
            assert norm > 0
            assert (parameter - before).abs().min() > optimizer.param_groups[0]["lr"]
        else:
            assert torch.equal(parameter, before)
            assert torch.equal(norm, previous)
        previous = norm.clone()


def test_apollo_state_roundtrip_preserves_fp32_and_next_update(cpu_apollo):
    parameter = torch.nn.Parameter(torch.full((5, 3), 0.5, dtype=torch.bfloat16))
    optimizer = optimizer_for(parameter)
    apollo_mini.patch_apollo_mini(optimizer)
    for magnitude in (0.25, 0.73):
        parameter.grad = torch.full_like(parameter, magnitude)
        optimizer.step_param(parameter, optimizer.param_groups[0])
    saved_parameter = parameter.detach().clone()
    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    buffer.seek(0)
    saved = torch.load(buffer, map_location="cpu", weights_only=True)
    parameter.grad = torch.full_like(parameter, 1.25)
    optimizer.step_param(parameter, optimizer.param_groups[0])
    expected_parameter = parameter.detach().clone()
    expected_state = copy.deepcopy(optimizer.state[parameter])
    expected_seed = cpu_apollo[-1]

    resumed_parameter = torch.nn.Parameter(saved_parameter)
    resumed = optimizer_for(resumed_parameter)
    apollo_mini.patch_apollo_mini(resumed)
    resumed.load_state_dict(saved)
    assert resumed.state[resumed_parameter]["apollo_first"].dtype == torch.float32
    assert resumed.state[resumed_parameter]["apollo_second"].dtype == torch.float32
    assert resumed.state[resumed_parameter]["apollo_previous_norm"].dtype == torch.float32
    resumed_parameter.grad = torch.full_like(resumed_parameter, 1.25)
    resumed.step_param(resumed_parameter, resumed.param_groups[0])
    assert cpu_apollo[-1] == expected_seed
    assert torch.equal(resumed_parameter, expected_parameter)
    for name, value in expected_state.items():
        actual = resumed.state[resumed_parameter][name]
        assert torch.equal(actual, value) if isinstance(value, torch.Tensor) else actual == value


def test_unsupported_parameters_keep_adafactor_fallback(cpu_apollo):
    parameter = torch.nn.Parameter(torch.tensor([1.0, -0.5, 0.125]))
    expected = torch.nn.Parameter(parameter.detach().clone())
    optimizer = optimizer_for(parameter)
    reference = optimizer_for(expected)
    apollo_mini.patch_apollo_mini(optimizer)
    parameter.grad = torch.tensor([0.2, -0.7, 1.1])
    expected.grad = parameter.grad.clone()
    optimizer.step_param(parameter, optimizer.param_groups[0])
    adafactor_step_param(reference, expected, reference.param_groups[0])
    assert torch.equal(parameter, expected)
    assert optimizer.state[parameter].keys() == reference.state[expected].keys()
    assert not cpu_apollo


def test_mixed_optimizer_state_and_unsupported_transition_are_rejected(cpu_apollo):
    parameter = torch.nn.Parameter(torch.zeros((2, 3), dtype=torch.bfloat16))
    optimizer = optimizer_for(parameter)
    apollo_mini.patch_apollo_mini(optimizer)
    parameter.grad = torch.ones_like(parameter)
    optimizer.state[parameter]["step"] = 1
    with pytest.raises(RuntimeError, match="existing Adafactor state"):
        optimizer.step_param(parameter, optimizer.param_groups[0])
    optimizer.state[parameter].clear()
    optimizer.step_param(parameter, optimizer.param_groups[0])
    optimizer._apollo_supports_step = lambda parameter, group: False
    with pytest.raises(RuntimeError, match="became unsupported"):
        optimizer.step_param(parameter, optimizer.param_groups[0])


@pytest.mark.parametrize("damage", ["mode", "basis", "moments", "step", "settings", "mixed"])
def test_optimizer_load_rejects_incompatible_state(cpu_apollo, damage):
    parameter = torch.nn.Parameter(torch.zeros((4, 3), dtype=torch.bfloat16))
    optimizer = optimizer_for(parameter)
    apollo_mini.patch_apollo_mini(optimizer)
    parameter.grad = torch.ones_like(parameter)
    optimizer.step_param(parameter, optimizer.param_groups[0])
    saved = copy.deepcopy(optimizer.state_dict())
    state = next(iter(saved["state"].values()))
    if damage == "mode":
        saved["param_groups"][0].pop("h3_apollo_mini")
    elif damage == "basis":
        state["apollo_basis"] = state["apollo_basis"].float()
    elif damage == "moments":
        state["apollo_first"] = state["apollo_first"].to(torch.bfloat16)
    elif damage == "step":
        state["apollo_step"] = 0
    elif damage == "mixed":
        state["exp_avg_sq"] = torch.ones(3)
    else:
        saved["param_groups"][0]["weight_decay"] = 0.01
    with pytest.raises(ValueError, match="APOLLO-Mini"):
        optimizer.load_state_dict(saved)


@pytest.mark.parametrize("saved_mode", [False, True])
def test_resume_mode_mismatch_is_rejected_before_weights_are_written(tmp_path, saved_mode):
    def setup(enabled):
        transformer = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)
        network = SimpleNamespace(transformer=transformer)
        optimizer = optimizer_for(*transformer.parameters())
        optimizer._h3_apollo_mini = enabled
        accelerator = SimpleNamespace(unwrap_model=lambda model: model, is_main_process=True)
        return transformer, network, DenseStateHooks(accelerator, network, optimizer)

    source, source_network, source_hooks = setup(saved_mode)
    with torch.no_grad():
        source.weight.fill_(1)
    source_hooks.save([source_network], [{}], str(tmp_path))
    source_hooks.complete_pending_state()
    target, target_network, target_hooks = setup(not saved_mode)
    with torch.no_grad():
        target.weight.fill_(2)
    before = target.weight.detach().clone()
    with pytest.raises(ValueError, match="APOLLO-Mini mode"):
        target_hooks.load([target_network], str(tmp_path))
    assert torch.equal(target.weight, before)


def test_standard_optimizer_rejects_apollo_group_on_load(cpu_apollo):
    parameter = torch.nn.Parameter(torch.zeros((2, 3), dtype=torch.bfloat16))
    optimizer = optimizer_for(parameter)
    apollo_mini.patch_apollo_mini(optimizer)
    saved = optimizer.state_dict()
    standard = optimizer_for(torch.nn.Parameter(torch.zeros_like(parameter)))
    install_adafactor_state_restore(standard)
    with pytest.raises(ValueError, match="APOLLO-Mini mode"):
        standard.load_state_dict(saved)


def test_accelerate_checkpoint_restores_apollo_continuation(cpu_apollo, tmp_path):
    from accelerate import Accelerator

    class DenseModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = torch.nn.Linear(3, 5, bias=False, dtype=torch.bfloat16)

    def setup():
        accelerator = Accelerator(cpu=True)
        model = DenseModel()
        raw_optimizer = optimizer_for(*model.parameters())
        model, wrapped_optimizer = accelerator.prepare(model, raw_optimizer)
        apollo_mini.patch_apollo_mini(raw_optimizer)
        register_dense_state_hooks(accelerator, model, wrapped_optimizer)
        return accelerator, model, raw_optimizer

    accelerator, model, optimizer = setup()
    parameter = model.transformer.weight
    for magnitude in (0.25, 0.73):
        parameter.grad = torch.full_like(parameter, magnitude)
        optimizer.step_param(parameter, optimizer.param_groups[0])
    accelerator.save_state(str(tmp_path))
    parameter.grad = torch.full_like(parameter, 1.25)
    optimizer.step_param(parameter, optimizer.param_groups[0])
    expected_parameter = parameter.detach().clone()
    expected_state = copy.deepcopy(optimizer.state[parameter])
    expected_seed = cpu_apollo[-1]
    accelerator.free_memory()

    accelerator, model, optimizer = setup()
    accelerator.load_state(str(tmp_path))
    parameter = model.transformer.weight
    parameter.grad = torch.full_like(parameter, 1.25)
    optimizer.step_param(parameter, optimizer.param_groups[0])
    assert cpu_apollo[-1] == expected_seed
    assert torch.equal(parameter, expected_parameter)
    for name, value in expected_state.items():
        actual = optimizer.state[parameter][name]
        assert torch.equal(actual, value) if isinstance(value, torch.Tensor) else actual == value
    accelerator.free_memory()


def test_apollo_dense_cli_is_opt_in_and_validates_requirements():
    from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer, create_parser

    parser = create_parser()
    trainer = MiniMaxH3Trainer()
    assert not parser.parse_args(["--sdpa"]).h3_apollo_mini
    trainer._validate_full_finetune_args(parser.parse_args(["--sdpa", "--adafactor_triton", "--h3_apollo_mini"]))
    with pytest.raises(ValueError, match="requires --adafactor_triton"):
        trainer._validate_full_finetune_args(parser.parse_args(["--sdpa", "--h3_apollo_mini"]))
    for setting in ("weight_decay=0.1", "beta1=0.9"):
        args = parser.parse_args(
            [
                "--sdpa",
                "--adafactor_triton",
                "--h3_apollo_mini",
                "--optimizer_args",
                "scale_parameter=False",
                "relative_step=False",
                "warmup_init=False",
                setting,
            ]
        )
        with pytest.raises(ValueError, match="--h3_apollo_mini requires"):
            trainer._validate_full_finetune_args(args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("shape", [(65, 33), (33, 65)])
def test_cuda_apollo_stochastic_resume_is_deterministic(shape):
    pytest.importorskip("triton")
    parameter = torch.nn.Parameter(torch.zeros(shape, device="cuda", dtype=torch.bfloat16))
    optimizer = optimizer_for(parameter)
    apollo_mini.patch_apollo_mini(optimizer)
    generator = torch.Generator(device="cuda").manual_seed(420)
    gradients = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) for _ in range(3)]
    for gradient in gradients[:2]:
        parameter.grad = gradient
        optimizer.step_param(parameter, optimizer.param_groups[0])
    saved_parameter = parameter.detach().clone()
    saved_state = copy.deepcopy(optimizer.state_dict())
    parameter.grad = gradients[2]
    optimizer.step_param(parameter, optimizer.param_groups[0])

    resumed_parameter = torch.nn.Parameter(saved_parameter)
    resumed = optimizer_for(resumed_parameter)
    apollo_mini.patch_apollo_mini(resumed)
    resumed.load_state_dict(saved_state)
    resumed_parameter.grad = gradients[2]
    resumed.step_param(resumed_parameter, resumed.param_groups[0])
    assert torch.equal(resumed_parameter, parameter)
    for key in ("apollo_basis", "apollo_first", "apollo_second", "apollo_previous_norm"):
        assert torch.equal(resumed.state[resumed_parameter][key], optimizer.state[parameter][key])
