"""Unit tests for opt-in H3 step telemetry and non-finite backward loss guard."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from musubi_tuner.gui_dashboard.command_builder import build_training_cmd
from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.minimax_h3.cache import H3_CONDITIONING_TASK_IDS, H3_CONDITIONING_TASK_KEY
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser


class _DummyAccelerator:
    def __init__(self) -> None:
        self.called = 0

    def backward(self, loss: torch.Tensor) -> None:
        self.called += 1


def _bare_trainer(*, nan_guard: bool = True) -> MiniMaxH3NetworkTrainer:
    trainer = object.__new__(MiniMaxH3NetworkTrainer)
    trainer._batch_read_only = False
    trainer._batch_backward_performed = False
    trainer._h3_nan_guard_enabled = nan_guard
    trainer._crepa = None
    trainer._scale_backward_loss = lambda loss: loss  # type: ignore[method-assign]
    return trainer


def test_internal_backward_rejects_nan_inf_and_post_scale_overflow() -> None:
    trainer = _bare_trainer(nan_guard=True)
    acc = _DummyAccelerator()
    with pytest.raises(FloatingPointError, match="Non-finite H3 training loss"):
        trainer._internal_backward(acc, torch.tensor(float("nan")))
    with pytest.raises(FloatingPointError, match="Non-finite H3 training loss"):
        trainer._internal_backward(acc, torch.tensor(float("inf")))
    with pytest.raises(FloatingPointError, match="Non-finite H3 training loss"):
        trainer._internal_backward(acc, torch.tensor([1.0, float("nan")]))
    trainer._scale_backward_loss = lambda loss: loss * float("inf")  # type: ignore[method-assign]
    with pytest.raises(FloatingPointError, match="Non-finite H3 training loss"):
        trainer._internal_backward(acc, torch.tensor(1.0))
    assert acc.called == 0

    trainer._scale_backward_loss = lambda loss: loss  # type: ignore[method-assign]
    trainer._internal_backward(acc, torch.tensor(0.5))
    assert acc.called == 1


def test_backward_loss_guard_respects_opt_in_flag() -> None:
    trainer_on = _bare_trainer(nan_guard=True)
    acc = _DummyAccelerator()
    with pytest.raises(FloatingPointError, match="Non-finite H3 training loss"):
        trainer_on.backward_loss(acc, torch.tensor(float("nan")))
    assert acc.called == 0

    trainer_off = _bare_trainer(nan_guard=False)
    trainer_off._internal_backward(acc, torch.tensor(float("nan")))
    assert acc.called == 1


def test_step_telemetry_metrics_reports_sigma_mode_and_dropout() -> None:
    trainer = _bare_trainer()
    inputs = SimpleNamespace(video_sigma=torch.tensor([0.75]), video_frame_sigma=None)
    batch_i2va = {
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["i2va"], dtype=torch.long)],
    }
    metrics = trainer._step_telemetry_metrics(batch_i2va, inputs, conditioning="empty")
    assert metrics == {
        "h3/video_sigma_effective": pytest.approx(0.75),
        "h3/mode_t2va": 0.0,
        "h3/mode_i2va": 1.0,
        "h3/caption_dropped": 1.0,
    }

    inputs_batched = SimpleNamespace(video_sigma=torch.tensor([0.5, 0.9]), video_frame_sigma=None)
    batch_mixed = {
        H3_CONDITIONING_TASK_KEY: torch.tensor([H3_CONDITIONING_TASK_IDS["t2va"], H3_CONDITIONING_TASK_IDS["i2va"]]),
    }
    metrics2 = trainer._step_telemetry_metrics(batch_mixed, inputs_batched, conditioning="prompt")
    assert metrics2["h3/video_sigma_effective"] == pytest.approx(0.7)
    assert metrics2["h3/mode_t2va"] == pytest.approx(0.5)
    assert metrics2["h3/mode_i2va"] == pytest.approx(0.5)
    assert metrics2["h3/caption_dropped"] == 0.0


def test_step_telemetry_cli_and_gui_builder(tmp_path: Path) -> None:
    parser = create_parser()
    assert parser.parse_args(["--sdpa"]).h3_log_step_telemetry is False
    assert parser.parse_args(["--sdpa", "--h3_log_step_telemetry"]).h3_log_step_telemetry is True

    config = ProjectConfig(project_dir=str(tmp_path))
    config.training.h3_model = "h3.safetensors"
    config.training.network_dim = 16
    config.training.h3_log_step_telemetry = True
    argv = build_training_cmd(config)
    assert "--h3_log_step_telemetry" in argv
