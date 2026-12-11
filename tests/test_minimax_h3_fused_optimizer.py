from types import SimpleNamespace

import pytest
import torch
from accelerate import Accelerator
from transformers import Adafactor

from musubi_tuner import minimax_h3_train as dense
from musubi_tuner import minimax_h3_train_network as lora
from musubi_tuner.minimax_h3.cache import (
    H3_CONDITIONING_TASK_IDS,
    H3_CONDITIONING_TASK_KEY,
    H3_TEXT_HIDDEN_KEY,
    H3_TEXT_TOKEN_TAGS_KEY,
)
from musubi_tuner.minimax_h3.training import H3ModelPrediction


def _optimizer(params, lr=0.1):
    return Adafactor(params, lr=lr, relative_step=False, scale_parameter=False)


def test_fused_lora_respects_accelerate_accumulation_and_resumed_lr():
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
    model = torch.nn.Linear(2, 1, bias=False)
    torch.nn.init.ones_(model.weight)
    reference = torch.nn.Parameter(model.weight.detach().clone())
    model, optimizer = accelerator.prepare(model, _optimizer(model.parameters()))
    raw = optimizer.optimizer
    lora.MiniMaxH3NetworkTrainer._install_fused_optimizer(SimpleNamespace(fused_backward_pass=True), accelerator, optimizer)
    raw.load_state_dict(raw.state_dict())
    raw.param_groups[0]["lr"] = 0.04
    gradients = [torch.tensor([[4.0, -2.0]]), torch.tensor([[-2.0, 6.0]])]
    for index, gradient in enumerate(gradients):
        with accelerator.accumulate(model):
            assert accelerator.sync_gradients == bool(index)
            accelerator.backward(model(gradient).sum())
            if index:
                assert raw.state[model.weight]["step"] == 1
                assert model.weight.grad is None
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if not index:
                assert not raw.state
                torch.testing.assert_close(model.weight, reference)
                torch.testing.assert_close(model.weight.grad, gradient / 2)

    reference.grad = sum(gradients) / 2
    expected = _optimizer([reference], lr=0.04)
    expected.step()
    torch.testing.assert_close(model.weight, reference, rtol=0, atol=0)
    torch.testing.assert_close(raw.state[model.weight], expected.state[reference])


@pytest.mark.parametrize("trainer_cls", [lora.MiniMaxH3NetworkTrainer, dense.MiniMaxH3Trainer])
def test_fused_rejects_fp16_and_runtime_scaler(trainer_cls):
    trainer = trainer_cls()
    args = SimpleNamespace(fused_backward_pass=True, mixed_precision="fp16")
    validate = trainer._validate_full_finetune_args if trainer_cls is dense.MiniMaxH3Trainer else trainer.handle_model_specific_args
    with pytest.raises(ValueError, match="GradScaler"):
        validate(args)
    args.mixed_precision = "bf16"
    accelerator = SimpleNamespace(num_processes=1, scaler=torch.amp.GradScaler("cpu"))
    with pytest.raises(ValueError, match="GradScaler"):
        trainer._install_fused_optimizer(args, accelerator, None)


def _batch(trainer, args, accelerator, tokens, *, pooled=True):
    trainer.dit_dtype = torch.float32
    video = torch.ones(len(tokens), 4, 2, 4, 4)
    batch = {
        "latents": video,
        "timesteps": [0.5] * len(tokens) if pooled else None,
        H3_TEXT_HIDDEN_KEY: [torch.ones(count, 8) for count in tokens],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(count, dtype=torch.long) for count in tokens],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"]) for _ in tokens],
    }
    return trainer.process_batch(
        args, accelerator, object(), None, batch, video, torch.zeros_like(video), None, torch.float32, torch.float32, None, 0
    )


def test_fused_serial_lora_steps_shared_and_first_only_parameters_once(monkeypatch):
    args = lora.create_parser().parse_args(
        ["--sdpa", "--fused_backward_pass", "--optimizer_type", "Adafactor", "--max_grad_norm", "0"]
    )
    trainer = lora.MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)
    shared, first_only = [torch.nn.Parameter(torch.ones(2)) for _ in range(2)]
    accelerator = Accelerator(cpu=True)
    optimizer = accelerator.prepare(_optimizer([shared, first_only]))
    trainer._install_fused_optimizer(args, accelerator, optimizer)
    g1, g2 = torch.tensor([4.0, -2.0]), torch.tensor([-2.0, 6.0])
    gradients = iter([g1, g2])

    def single(*args, **kwargs):
        gradient = next(gradients)
        if gradient is g1:
            return (shared + first_only).dot(g1), {}
        assert not optimizer.state
        torch.testing.assert_close(shared, torch.ones_like(shared))
        torch.testing.assert_close(shared.grad, g1 / 2)
        return shared.dot(g2), {}

    monkeypatch.setattr(trainer, "_process_single_batch", single)
    loss, _ = _batch(trainer, args, accelerator, [2, 2])
    trainer.backward_loss(accelerator, loss)
    assert optimizer.state[shared]["step"] == 1 and shared.grad is None
    assert first_only not in optimizer.state
    torch.testing.assert_close(first_only.grad, g1 / 2)
    optimizer.step()
    for param, grad in [(shared, (g1 + g2) / 2), (first_only, g1 / 2)]:
        expected = torch.nn.Parameter(torch.ones_like(param))
        expected.grad = grad
        reference = _optimizer([expected])
        reference.step()
        torch.testing.assert_close(param, expected)
        torch.testing.assert_close(optimizer.state[param], reference.state[expected])


@pytest.mark.parametrize("fused_lora", [True, False], ids=["fused-lora", "ordinary-dense"])
def test_text_groups_share_one_update(monkeypatch, fused_lora):
    module = lora if fused_lora else dense
    trainer = lora.MiniMaxH3NetworkTrainer() if fused_lora else dense.MiniMaxH3Trainer()
    args = module.create_parser().parse_args(["--sdpa", "--h3_batched_microbatch"])
    args.fused_backward_pass = fused_lora
    accelerator = Accelerator(cpu=True)
    weight = torch.nn.Parameter(torch.tensor([2.0]))
    optimizer = accelerator.prepare(_optimizer([weight]))
    trainer._install_fused_optimizer(args, accelerator, optimizer)
    monkeypatch.setattr(lora, "_BATCHED_MASKLESS_ROW_LIMIT", 0)
    groups = []

    def batched(transformer, calls, padded_to, *, independent_timesteps):
        assert independent_timesteps
        assert not optimizer.state and weight.item() == 2.0
        if groups:
            assert weight.grad is not None
        groups.append(padded_to)
        return [H3ModelPrediction(video=weight.expand_as(call["video_hidden_states"]), audio=None) for call in calls]

    trainer.backend = SimpleNamespace(predict_training_batched=batched)
    loss, _ = _batch(trainer, args, accelerator, [3, 2])
    assert groups == [2, 3]
    trainer.backward_loss(accelerator, loss)
    assert bool(optimizer.state) == fused_lora
    optimizer.step()
    assert optimizer.state[weight]["step"] == 1


@pytest.mark.parametrize(
    "flags,tokens,route",
    [
        ([], [2, 2], "Serial"),
        (["--h3_immiscible"], [2, 2], "Serial"),
        (["--h3_batched_microbatch"], [2, 3], "text length"),
        (["--h3_soar_weight", "0.5"], [2], "SOAR"),
        (["--h3_dop_loss_weight", "0.5", "--h3_dop_probability", "1"], [2], "DOP"),
    ],
)
def test_fused_dense_rejects_multiple_backwards_before_first_forward(monkeypatch, flags, tokens, route):
    trainer = dense.MiniMaxH3Trainer()
    args = dense.create_parser().parse_args(["--sdpa", *flags])
    trainer._validate_full_finetune_args(args)
    monkeypatch.setattr(lora, "_BATCHED_MASKLESS_ROW_LIMIT", 0)

    def unexpected_forward(*args, **kwargs):
        pytest.fail("dense multi-backward batch reached a forward")

    trainer.backend = SimpleNamespace(predict_training_batched=unexpected_forward)
    monkeypatch.setattr(trainer, "_predict", unexpected_forward)
    with pytest.raises(ValueError, match=f"fused_backward_pass.*{route}"):
        _batch(trainer, args, Accelerator(cpu=True), tokens)


@pytest.mark.parametrize("two_sigma,pooled", [(False, False), (False, True), (True, False)])
def test_fused_dense_allows_one_batched_backward(two_sigma, pooled):
    trainer = dense.MiniMaxH3Trainer()
    args = dense.create_parser().parse_args(["--sdpa", "--h3_multi_timestep_per_clip" if two_sigma else "--h3_batched_microbatch"])
    trainer._validate_full_finetune_args(args)
    if not pooled:
        trainer._base_sigma = lambda *args: torch.tensor([0.5])
    accelerator = Accelerator(cpu=True)
    weight = torch.nn.Parameter(torch.tensor([2.0]))
    optimizer = accelerator.prepare(_optimizer([weight]))
    trainer._install_fused_optimizer(args, accelerator, optimizer)
    forwards = []

    def batched(transformer, calls, padded_to, *, independent_timesteps=False):
        forwards.append((len(calls), independent_timesteps))
        return [H3ModelPrediction(video=call["video_hidden_states"] * weight, audio=None) for call in calls]

    trainer.backend = SimpleNamespace(predict_training_batched=batched)
    loss, _ = _batch(trainer, args, accelerator, [2] if two_sigma else [2, 2], pooled=pooled)
    assert forwards == [(2, two_sigma or pooled)]
    assert not optimizer.state
    trainer.backward_loss(accelerator, loss)
    assert weight.grad is None and optimizer.state[weight]["step"] == 1
    optimizer.step()
    assert optimizer.state[weight]["step"] == 1
