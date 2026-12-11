import copy
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer
from musubi_tuner.training.trainer_base import NetworkTrainer


class _Trainer(NetworkTrainer):
    def __init__(self) -> None:
        self.post_steps = 0

    def on_post_optimizer_step(self, *args, **kwargs) -> None:
        self.post_steps += 1


class _Scheduler:
    def __init__(self) -> None:
        self.steps = 0

    def step(self) -> None:
        self.steps += 1


def test_read_only_optimizer_step_clears_gradients_without_mutating_training_state() -> None:
    trainer = _Trainer()
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.AdamW([parameter], lr=0.1, weight_decay=0.5)
    scheduler = _Scheduler()
    accelerator = SimpleNamespace(sync_gradients=True, optimizer_step_was_skipped=False)
    fused_steps = []
    parameter.grad = torch.tensor(1.5)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    state_before = copy.deepcopy(optimizer.state_dict())
    parameter.grad = torch.tensor(3.0)
    before = parameter.detach().clone()

    assert (
        trainer._run_optimizer_step(
            SimpleNamespace(scale_weight_norms=1.0),
            accelerator,
            None,
            None,
            optimizer,
            scheduler,
            lambda actual: fused_steps.append(actual),
            7,
            skip=True,
        )
        is None
    )

    torch.testing.assert_close(parameter, before)
    assert parameter.grad is None
    actual_state = optimizer.state_dict()
    assert actual_state["param_groups"] == state_before["param_groups"]
    for key, expected in state_before["state"][0].items():
        torch.testing.assert_close(actual_state["state"][0][key], expected, rtol=0, atol=0)
    assert scheduler.steps == 0
    assert trainer.post_steps == 0
    assert fused_steps == []


def test_ordinary_optimizer_step_preserves_existing_update_contract() -> None:
    trainer = _Trainer()
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scheduler = _Scheduler()
    accelerator = SimpleNamespace(sync_gradients=True, optimizer_step_was_skipped=False)
    fused_steps = []
    parameter.grad = torch.tensor(3.0)

    trainer._run_optimizer_step(
        SimpleNamespace(),
        accelerator,
        None,
        None,
        optimizer,
        scheduler,
        lambda actual: fused_steps.append(actual),
        7,
        skip=False,
    )

    torch.testing.assert_close(parameter, torch.tensor(1.7))
    assert parameter.grad is None
    assert scheduler.steps == 1
    assert trainer.post_steps == 1
    assert fused_steps == [optimizer]


def test_only_regularized_steps_update_progress_postfix() -> None:
    source = (Path(__file__).parents[1] / "src/musubi_tuner/training/trainer_base.py").read_text(encoding="utf-8")
    assert any(
        isinstance(node, ast.If)
        and ast.unparse(node.test) == "norm_stats is not None"
        and any(isinstance(child, ast.Attribute) and child.attr == "set_postfix" for child in ast.walk(node))
        for node in ast.walk(ast.parse(source))
    )


@pytest.mark.parametrize("size,k", [(9, 4), (10, 4), (3, 4), (8, 4), (3, 1)])
def test_accumulation_means_include_main_staged_and_grouped_backwards(size, k):
    trainer = MiniMaxH3NetworkTrainer()
    accelerator = SimpleNamespace(backward=lambda loss: (loss / k).backward(), _h3_final_backward=True)
    params = torch.nn.Parameter(torch.ones(3))
    gradients = []
    for step in range(size):
        trainer._accumulation_tail_scale = trainer._accumulation_scale(step, size, k)
        trainer._internal_backward(accelerator, params[1] / 2)
        trainer._internal_backward(accelerator, params[1] / 2)
        trainer._internal_backward(accelerator, params[2], final=True)
        trainer.backward_loss(accelerator, params[0])
        assert accelerator._h3_final_backward
        if (step + 1) % k == 0 or step + 1 == size:
            gradients.append(params.grad.tolist())
            params.grad = None
    assert gradients == [[1.0] * 3] * ((size + k - 1) // k)


def test_optimizer_clamps_before_teacher_and_adapter_ema_only_on_success(monkeypatch):
    trainer = MiniMaxH3NetworkTrainer()
    network = torch.nn.Linear(1, 1, bias=False)
    network.weight.detach().zero_()
    events = []
    accelerator = SimpleNamespace(
        sync_gradients=False, optimizer_step_was_skipped=False, device=torch.device("cpu"), unwrap_model=lambda model: model
    )
    args = SimpleNamespace(scale_weight_norms=1.0, h3_adapter_ema_decay=0.5)
    optimizer = torch.optim.SGD(network.parameters(), lr=1.0)
    scheduler = _Scheduler()
    step = optimizer.step

    def update():
        events.append("step")
        if not accelerator.optimizer_step_was_skipped:
            step()

    def clamp(limit, device):
        events.append("clamp")
        assert network.weight.item() == 2.0
        network.weight.detach().clamp_(max=limit)
        return 1, limit, limit

    monkeypatch.setattr(optimizer, "step", update)
    network.apply_max_norm_regularization = clamp
    monkeypatch.setattr(trainer, "_update_privileged_teacher_ema", lambda *a: events.append(("teacher", network.weight.item())))
    monkeypatch.setattr(trainer, "snapshot_teacher", lambda *a: events.append("snapshot"))

    def run():
        (-network.weight.sum()).backward()
        return trainer._run_optimizer_step(args, accelerator, network, None, optimizer, scheduler, None, 0, skip=False)

    assert run() is None
    assert not events and network.weight.item() == 0 and network.weight.grad.item() == -1
    assert trainer._adapter_ema is None
    accelerator.sync_gradients = True
    assert run() == (1, 1.0, 1.0)
    assert events == ["step", "clamp", ("teacher", 1.0), "snapshot"]
    assert trainer._adapter_ema["weight"].item() == network.weight.item() == 1.0
    events.clear()
    accelerator.optimizer_step_was_skipped = True
    assert run() is None
    assert events == ["step"] and network.weight.grad is None
    assert trainer._adapter_ema_updates == 0
    assert trainer.skipped_optimizer_steps == 1


@pytest.mark.parametrize("flags", [{"h3_adapter_ema_decay": 0.9}, {"h3_validate_ema": True}])
def test_dense_rejects_adapter_ema(flags):
    with pytest.raises(ValueError, match="require LoRA adapters"):
        MiniMaxH3Trainer()._validate_full_finetune_args(SimpleNamespace(**flags))
