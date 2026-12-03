import copy
import io
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from musubi_tuner.optimizers import AdamWCWD


def _scalar_step(weights, first, second, gradients, step, *, lr, betas, eps, weight_decay):
    beta1, beta2 = betas
    first = [beta1 * m + (1 - beta1) * grad for m, grad in zip(first, gradients)]
    second = [beta2 * v + (1 - beta2) * grad * grad for v, grad in zip(second, gradients)]
    update = [(m / (1 - beta1**step)) / (math.sqrt(v / (1 - beta2**step)) + eps) for m, v in zip(first, second)]
    weights = [
        weight - lr * (direction + (weight_decay * weight if direction * weight >= 0 else 0))
        for weight, direction in zip(weights, update)
    ]
    return weights, first, second


def test_matches_independent_scalar_rule_before_parameter_update():
    config = {"lr": 0.2, "betas": (0.8, 0.95), "eps": 0.001, "weight_decay": 0.3}
    weights = [0.05, -0.05, 0.0, 3.0, -4.0, 1.5]
    first, second = [0.0] * len(weights), [0.0] * len(weights)
    param = nn.Parameter(torch.tensor(weights, dtype=torch.float64))
    optimizer = AdamWCWD([param], **config)
    gradients = [[1.0, 1.0, -0.4, 0.0, 0.0, -0.3], [-0.1, -2.0, 1.0, 0.0, 0.0, 0.1]]
    for step, grad in enumerate(gradients, 1):
        weights, first, second = _scalar_step(weights, first, second, grad, step, **config)
        param.grad = torch.tensor(grad, dtype=param.dtype)
        optimizer.step()
        torch.testing.assert_close(param.detach(), torch.tensor(weights, dtype=param.dtype), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            optimizer.state[param]["exp_avg"], torch.tensor(first, dtype=param.dtype), rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            optimizer.state[param]["exp_avg_sq"], torch.tensor(second, dtype=param.dtype), rtol=1e-12, atol=1e-12
        )
    # First coordinate crosses zero on step 1; on step 2 its gradient and
    # momentum disagree. This distinguishes both pre-step and momentum gating.
    assert weights[0] < 0 and gradients[1][0] < 0 and first[0] > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("amsgrad,maximize", [(False, False), (True, False), (False, True), (True, True)])
def test_zero_decay_matches_pytorch_adamw_with_mixed_groups(dtype, amsgrad, maximize):
    initial = [[1.0, -2.0], [3.0, 0.0]]
    candidate = [nn.Parameter(torch.tensor(p, dtype=dtype)) for p in initial]
    reference = [nn.Parameter(torch.tensor(p, dtype=dtype)) for p in initial]

    def groups(params):
        return [
            {"params": [params[0]], "lr": 0.01, "betas": (0.8, 0.98), "weight_decay": 0.0, "amsgrad": amsgrad},
            {"params": [params[1]], "lr": 0.02, "betas": (0.7, 0.9), "eps": 0.001, "weight_decay": 0.0},
        ]

    ours = AdamWCWD(groups(candidate), maximize=maximize)
    torch_opt = torch.optim.AdamW(groups(reference), maximize=maximize, foreach=False)
    for grads in ([[1.0, -0.5], [0.0, 2.0]], [[-0.1, 0.8], [-0.2, -1.0]], [[0.0, 0.0], [1.0, -0.5]]):
        for ours_param, torch_param, grad in zip(candidate, reference, grads):
            ours_param.grad = torch.tensor(grad, dtype=dtype)
            torch_param.grad = ours_param.grad.clone()
        ours.step()
        torch_opt.step()
        for ours_param, torch_param in zip(candidate, reference):
            torch.testing.assert_close(ours_param, torch_param, rtol=0, atol=0)
            for name in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(ours.state[ours_param][name], torch_opt.state[torch_param][name], rtol=0, atol=0)


def test_zero_and_none_gradient_semantics():
    zero = nn.Parameter(torch.tensor([2.0, -3.0]))
    none = nn.Parameter(torch.tensor([4.0]))
    optimizer = AdamWCWD([zero, none], lr=0.1, weight_decay=0.2)
    zero.grad = torch.zeros_like(zero)
    optimizer.step()
    torch.testing.assert_close(zero, torch.tensor([1.96, -2.94]))
    assert none not in optimizer.state
    assert none.item() == 4.0
    zero.grad = None
    previous = zero.detach().clone()
    optimizer.step()
    torch.testing.assert_close(zero, previous, rtol=0, atol=0)
    assert optimizer.state[zero]["step"].item() == 1


def test_zero_gradient_still_gates_decay_using_existing_momentum():
    candidate = nn.Parameter(torch.tensor([-1.0, 1.0], dtype=torch.float64))
    reference = nn.Parameter(candidate.detach().clone())
    optimizer = AdamWCWD([candidate], lr=0.1, weight_decay=0.2)
    no_decay = torch.optim.AdamW([reference], lr=0.1, weight_decay=0.0, foreach=False)
    for grad in ([1.0, -1.0], [0.0, 0.0]):
        candidate.grad = torch.tensor(grad, dtype=candidate.dtype)
        reference.grad = candidate.grad.clone()
        optimizer.step()
        no_decay.step()
        torch.testing.assert_close(candidate, reference, rtol=0, atol=0)


def test_sign_gating_does_not_underflow_on_bfloat16():
    conflict = nn.Parameter(torch.tensor([1e-30], dtype=torch.bfloat16))
    zero_update = nn.Parameter(torch.tensor([1e-30], dtype=torch.bfloat16))
    initial = conflict.detach().clone()
    optimizer = AdamWCWD([conflict, zero_update], lr=0.5, weight_decay=0.5, eps=1e20)
    conflict.grad = torch.tensor([-1e-30], dtype=torch.bfloat16)
    zero_update.grad = torch.zeros_like(zero_update)
    optimizer.step()
    torch.testing.assert_close(conflict, initial, rtol=0, atol=0)
    torch.testing.assert_close(zero_update, initial * 0.75, rtol=0, atol=0)


def test_state_serialization_resume_matches_uninterrupted():
    original = nn.Parameter(torch.tensor([1.0, -2.0, 0.0], dtype=torch.float64))
    optimizer = AdamWCWD([original], lr=0.01, betas=(0.8, 0.97), amsgrad=True)
    for gradient in ([1.0, -2.0, 0.1], [-0.1, -3.0, -0.1]):
        original.grad = torch.tensor(gradient, dtype=original.dtype)
        optimizer.step()
    saved = io.BytesIO()
    torch.save(copy.deepcopy(optimizer.state_dict()), saved)
    saved.seek(0)
    resumed = nn.Parameter(original.detach().clone())
    restored = AdamWCWD([resumed], lr=0.5, amsgrad=True)
    restored.load_state_dict(torch.load(saved, weights_only=True))
    for gradient in ([0.2, 1.0, -0.3], [0.0, -1.0, 0.5]):
        original.grad = torch.tensor(gradient, dtype=original.dtype)
        resumed.grad = original.grad.clone()
        optimizer.step()
        restored.step()
        torch.testing.assert_close(resumed, original, rtol=0, atol=0)
        for key in ("step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            torch.testing.assert_close(restored.state[resumed][key], optimizer.state[original][key], rtol=0, atol=0)


def test_sparse_gradient_fails_before_any_update():
    first, second = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2))
    first.grad = torch.ones_like(first)
    second.grad = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([1.0]), (2,), check_invariants=True)
    optimizer = AdamWCWD([first, second])
    with pytest.raises(RuntimeError, match="sparse"):
        optimizer.step()
    torch.testing.assert_close(first, torch.ones_like(first))
    assert not optimizer.state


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


def test_h3_loraplus_zero_b_initialization_and_lr_groups():
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser

    torch.manual_seed(11)
    args = create_parser().parse_args(
        [
            "--sdpa",
            "--network_module",
            "networks.lora_minimax_h3",
            "--network_dim",
            "2",
            "--network_alpha",
            "2",
            "--network_args",
            "loraplus_lr_ratio=2",
            "--optimizer_type",
            "AdamWCWD",
            "--learning_rate",
            "0.01",
        ]
    )
    model = _Transformer()
    trainer = MiniMaxH3NetworkTrainer()
    accelerator = SimpleNamespace(device=torch.device("cpu"), print=lambda *_a, **_kw: None)
    network = trainer._build_network(args, accelerator, model, None, torch.float32)
    groups, _ = network.prepare_optimizer_params(unet_lr=0.01)
    _, _, optimizer, _, _ = trainer.get_optimizer(args, groups)
    assert [group["lr"] for group in optimizer.param_groups] == [0.01, 0.02]
    up = network.unet_loras[0].lora_up.weight
    assert torch.count_nonzero(up) == 0
    model(torch.tensor([[0.5, -0.75, 0.25, 1.0]])).square().mean().backward()
    assert torch.count_nonzero(up.grad) > 0
    expected = nn.Parameter(up.detach().clone())
    expected.grad = up.grad.clone()
    torch_opt = torch.optim.AdamW([expected], lr=0.02, weight_decay=0.0, foreach=False)
    optimizer.step()
    torch_opt.step()
    torch.testing.assert_close(up, expected, rtol=0, atol=0)
    assert torch.count_nonzero(up) > 0


def test_h3_dashboard_command_builds_adamw_cwd(tmp_path):
    from musubi_tuner.gui_dashboard.command_builder import build_training_cmd
    from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser

    config = ProjectConfig(project_dir=str(tmp_path))
    config.training.model_type = "minimax_h3"
    config.training.h3_model = "h3.safetensors"
    config.training.optimizer_type = "AdamWCWD"
    config.training.learning_rate = 0.002
    config.training.optimizer_args = "betas=(0.8,0.98) weight_decay=0.1"
    command = build_training_cmd(ProjectConfig.model_validate_json(config.model_dump_json()))
    script_index = next(i for i, arg in enumerate(command) if arg.endswith("minimax_h3_train_network.py"))
    args = create_parser().parse_args(command[script_index + 1 :])
    _, _, optimizer, _, _ = MiniMaxH3NetworkTrainer().get_optimizer(args, [nn.Parameter(torch.ones(2))])
    assert isinstance(optimizer, AdamWCWD)
    assert optimizer.param_groups[0]["lr"] == 0.002
    assert optimizer.param_groups[0]["betas"] == (0.8, 0.98)
    assert optimizer.param_groups[0]["weight_decay"] == 0.1
