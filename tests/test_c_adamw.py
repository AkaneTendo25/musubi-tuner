import copy
import io
import math

import pytest
import torch

from musubi_tuner.optimizers import CAdamW


def _reference_step(weights, first, second, gradients, step, *, lr, betas, eps, weight_decay):
    beta1, beta2 = betas
    first = [beta1 * m + (1 - beta1) * g for m, g in zip(first, gradients)]
    second = [beta2 * v + (1 - beta2) * g * g for v, g in zip(second, gradients)]
    agreement = [m * g > 0 for m, g in zip(first, gradients)]
    scale = 1 / max(sum(agreement) / len(agreement), 1e-3)
    updated = [
        weight * (1 - lr * weight_decay) - lr * (m / (1 - beta1**step)) / (math.sqrt(v / (1 - beta2**step)) + eps) * scale * active
        for weight, m, v, active in zip(weights, first, second, agreement)
    ]
    return updated, first, second


def test_steps_match_independent_scalar_reference():
    config = {"lr": 0.02, "betas": (0.9, 0.98), "eps": 0.002, "weight_decay": 0.04}
    weights = [1.5, -1.0, 0.2, 0.8]
    first, second = [0.0] * 4, [0.0] * 4
    param = torch.nn.Parameter(torch.tensor(weights, dtype=torch.float64))
    optimizer = CAdamW([param], **config)
    gradients = [[0.4, -0.6, 0.2, 0.0], [-0.1, 0.8, 0.0, 0.2], [0.2, -0.8, -0.9, 0.0]]

    for step, grad in enumerate(gradients, 1):
        weights, first, second = _reference_step(weights, first, second, grad, step, **config)
        param.grad = torch.tensor(grad, dtype=param.dtype)
        optimizer.step()
        torch.testing.assert_close(param.detach(), torch.tensor(weights, dtype=param.dtype), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            optimizer.state[param]["exp_avg"], torch.tensor(first, dtype=param.dtype), rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            optimizer.state[param]["exp_avg_sq"], torch.tensor(second, dtype=param.dtype), rtol=1e-12, atol=1e-12
        )
        assert optimizer.state[param]["step"].item() == step


def test_agreement_fraction_is_clamped_per_parameter_tensor():
    config = {"lr": 0.001, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0}
    size = 2001
    weights, first, second = [0.0] * size, [0.0] * size, [0.0] * size
    param = torch.nn.Parameter(torch.zeros(size, dtype=torch.float64))
    optimizer = CAdamW([param], **config)
    for step, gradients in enumerate([[1.0] * size, [1.0] + [-0.1] * (size - 1)], 1):
        weights, first, second = _reference_step(weights, first, second, gradients, step, **config)
        param.grad = torch.tensor(gradients, dtype=param.dtype)
        optimizer.step()
        torch.testing.assert_close(param.detach(), torch.tensor(weights, dtype=param.dtype), rtol=1e-12, atol=1e-12)


def test_mask_normalization_is_independent_for_parameters_in_one_group():
    config = {"lr": 0.02, "betas": (0.9, 0.98), "eps": 0.002, "weight_decay": 0.04}
    params = [torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float64)) for _ in range(2)]
    optimizer = CAdamW(params, **config)
    refs = [([1.0, 2.0], [0.0, 0.0], [0.0, 0.0]) for _ in params]
    for step, grads in enumerate([[[1.0, 1.0], [1.0, 1.0]], [[-0.1, 1.0], [1.0, 1.0]]], 1):
        for i, (param, grad) in enumerate(zip(params, grads)):
            refs[i] = _reference_step(*refs[i], grad, step, **config)
            param.grad = torch.tensor(grad, dtype=param.dtype)
        optimizer.step()
        for param, (weights, _, _) in zip(params, refs):
            torch.testing.assert_close(param, torch.tensor(weights, dtype=param.dtype), rtol=1e-12, atol=1e-12)


def test_bfloat16_moments_stay_finite_and_follow_parameter_dtype():
    param = torch.nn.Parameter(torch.tensor([1.0, -1.0, 0.5], dtype=torch.bfloat16))
    optimizer = CAdamW([param], lr=0.01)
    for grad in ([0.2, -0.3, 0.4], [-0.1, -0.2, 0.0]):
        param.grad = torch.tensor(grad, dtype=param.dtype)
        optimizer.step()
    assert torch.isfinite(param).all()
    for key in ("exp_avg", "exp_avg_sq"):
        assert optimizer.state[param][key].dtype == param.dtype
        assert torch.isfinite(optimizer.state[param][key]).all()


def test_none_and_zero_gradients_have_adamw_decay_and_state_semantics():
    param = torch.nn.Parameter(torch.tensor([2.0, 3.0]))
    untouched = torch.nn.Parameter(torch.tensor([4.0]))
    optimizer = CAdamW([param, untouched], lr=0.1, betas=(0.9, 0.99), weight_decay=0.2)
    param.grad = torch.tensor([1.0, -1.0])
    optimizer.step()
    previous_param = param.detach().clone()
    previous_avg = optimizer.state[param]["exp_avg"].clone()
    param.grad = torch.zeros_like(param)
    optimizer.step()
    torch.testing.assert_close(param, previous_param * 0.98)
    torch.testing.assert_close(optimizer.state[param]["exp_avg"], previous_avg * 0.9)
    assert untouched not in optimizer.state
    assert untouched.item() == 4.0
    saved = param.detach().clone()
    param.grad = None
    optimizer.step()
    torch.testing.assert_close(param, saved)
    assert optimizer.state[param]["step"].item() == 2


@pytest.mark.parametrize("amsgrad,maximize", [(False, False), (True, False), (False, True), (True, True)])
def test_matching_sign_updates_match_pytorch_adamw_with_mixed_groups(amsgrad, maximize):
    initial = [[1.0, -2.0], [3.0]]
    candidate = [torch.nn.Parameter(torch.tensor(p, dtype=torch.float64)) for p in initial]
    reference = [torch.nn.Parameter(torch.tensor(p, dtype=torch.float64)) for p in initial]

    def groups(params):
        return [
            {"params": [params[0]], "lr": 0.01, "betas": (0.8, 0.98), "weight_decay": 0.04, "amsgrad": amsgrad},
            {"params": [params[1]], "lr": 0.02, "betas": (0.7, 0.9), "eps": 0.001, "weight_decay": 0.2},
        ]

    candidate_opt = CAdamW(groups(candidate), maximize=maximize)
    reference_opt = torch.optim.AdamW(groups(reference), maximize=maximize, foreach=False)
    for multiplier in [1.0, 2.0, 0.3]:
        for cand, ref in zip(candidate, reference):
            cand.grad = torch.full_like(cand, multiplier)
            ref.grad = cand.grad.clone()
        candidate_opt.step()
        reference_opt.step()
        for cand, ref in zip(candidate, reference):
            torch.testing.assert_close(cand, ref, rtol=1e-12, atol=1e-12)


def test_state_serialization_resume_matches_uninterrupted():
    initial = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64)
    original = torch.nn.Parameter(initial.clone())
    optimizer = CAdamW([original], lr=0.01, betas=(0.8, 0.97), amsgrad=True)
    for gradient in ([1.0, -2.0, 0.1], [-0.1, -3.0, -0.1]):
        original.grad = torch.tensor(gradient, dtype=original.dtype)
        optimizer.step()
    saved_state = io.BytesIO()
    torch.save(copy.deepcopy(optimizer.state_dict()), saved_state)
    saved_state.seek(0)
    resumed = torch.nn.Parameter(original.detach().clone())
    resumed_optimizer = CAdamW([resumed], lr=0.5, amsgrad=True)
    resumed_optimizer.load_state_dict(torch.load(saved_state, weights_only=True))

    for gradient in ([0.2, 1.0, -0.3], [0.0, -1.0, 0.5]):
        original.grad = torch.tensor(gradient, dtype=original.dtype)
        resumed.grad = original.grad.clone()
        optimizer.step()
        resumed_optimizer.step()
        torch.testing.assert_close(resumed, original, rtol=0, atol=0)
        for key in ("step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            torch.testing.assert_close(resumed_optimizer.state[resumed][key], optimizer.state[original][key], rtol=0, atol=0)


def test_sparse_gradients_fail_before_any_parameter_changes():
    first = torch.nn.Parameter(torch.ones(2))
    second = torch.nn.Parameter(torch.ones(2))
    first.grad = torch.ones_like(first)
    second.grad = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([1.0]), (2,), check_invariants=True)
    optimizer = CAdamW([first, second])
    with pytest.raises(RuntimeError, match="sparse"):
        optimizer.step()
    torch.testing.assert_close(first, torch.ones_like(first))
    assert not optimizer.state


def test_h3_parser_selects_c_adamw_and_forwards_options():
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser

    args = create_parser().parse_args(
        ["--optimizer_type", "CAdamW", "--learning_rate", "0.002", "--optimizer_args", "betas=(0.8,0.98)", "weight_decay=0.1"]
    )
    param = torch.nn.Parameter(torch.tensor([2.0, 3.0]))
    name, _, optimizer, _, _ = MiniMaxH3NetworkTrainer().get_optimizer(args, [param])
    assert name.endswith(".CAdamW")
    assert isinstance(optimizer, CAdamW)
    assert optimizer.param_groups[0]["lr"] == 0.002
    assert optimizer.param_groups[0]["betas"] == (0.8, 0.98)
    assert optimizer.param_groups[0]["weight_decay"] == 0.1
    param.grad = torch.tensor([1.0, -1.0])
    optimizer.step()
    assert optimizer.state[param]["step"].item() == 1


def test_h3_dashboard_command_builds_c_adamw(tmp_path):
    from musubi_tuner.gui_dashboard.command_builder import build_training_cmd
    from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser

    config = ProjectConfig(project_dir=str(tmp_path))
    config.training.model_type = "minimax_h3"
    config.training.h3_model = "h3.safetensors"
    config.training.optimizer_type = "CAdamW"
    config.training.learning_rate = 0.002
    config.training.optimizer_args = "betas=(0.8,0.98) weight_decay=0.1"
    command = build_training_cmd(ProjectConfig.model_validate_json(config.model_dump_json()))
    script_index = next(i for i, arg in enumerate(command) if arg.endswith("minimax_h3_train_network.py"))
    args = create_parser().parse_args(command[script_index + 1 :])
    _, _, optimizer, _, _ = MiniMaxH3NetworkTrainer().get_optimizer(args, [torch.nn.Parameter(torch.ones(2))])
    assert isinstance(optimizer, CAdamW)
    assert optimizer.param_groups[0]["lr"] == 0.002
    assert optimizer.param_groups[0]["betas"] == (0.8, 0.98)
    assert optimizer.param_groups[0]["weight_decay"] == 0.1
