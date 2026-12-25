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


def test_step_telemetry_metrics_deferred_mode_returns_device_scalars_and_materializes() -> None:
    trainer = _bare_trainer()
    trainer._h3_force_deferred_telemetry = True

    inputs1 = SimpleNamespace(video_sigma=torch.tensor([0.75]), video_frame_sigma=None)
    batch1 = {H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["i2va"], dtype=torch.long)]}
    m1 = trainer._step_telemetry_metrics(batch1, inputs1, conditioning="empty")
    assert isinstance(m1["h3/video_sigma_effective"], torch.Tensor)
    assert isinstance(m1["h3/mode_t2va"], torch.Tensor)
    assert isinstance(m1["h3/mode_i2va"], torch.Tensor)
    assert m1["h3/video_sigma_effective"].ndim == 0

    inputs2 = SimpleNamespace(video_sigma=torch.tensor([0.5, 0.9]), video_frame_sigma=None)
    batch2 = {
        H3_CONDITIONING_TASK_KEY: torch.tensor([H3_CONDITIONING_TASK_IDS["t2va"], H3_CONDITIONING_TASK_IDS["i2va"]]),
    }
    m2 = trainer._step_telemetry_metrics(batch2, inputs2, conditioning="prompt")
    assert isinstance(m2["h3/video_sigma_effective"], torch.Tensor)
    assert isinstance(m2["h3/mode_t2va"], torch.Tensor)
    assert isinstance(m2["h3/mode_i2va"], torch.Tensor)

    averaged = trainer._average_batch_metrics([m1, m2])
    resolved = trainer._materialize_metrics(averaged)
    assert resolved["h3/video_sigma_effective"] == pytest.approx(0.725)
    assert resolved["h3/mode_t2va"] == pytest.approx(0.25)
    assert resolved["h3/mode_i2va"] == pytest.approx(0.75)
    assert resolved["h3/caption_dropped"] == pytest.approx(0.5)


def test_deferred_nan_guard_protects_fp32_and_bf16_params_and_raises_in_resolve() -> None:
    from transformers import Adafactor

    from musubi_tuner.modules.adafactor_fused import nonfinite_grad_skip_count, patch_adafactor_fused

    torch.manual_seed(11)
    w_bf16 = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
    w_fp32 = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
    optimizer = Adafactor([w_bf16, w_fp32], lr=0.05, relative_step=False, scale_parameter=False, warmup_init=False)
    patch_adafactor_fused(optimizer)
    optimizer._h3_nonfinite_grad_guard = True
    optimizer._h3_force_branchless_guard = True

    class _FusedAcc(_DummyAccelerator):
        def __init__(self, opt) -> None:
            super().__init__()
            self._h3_fused_optimizer = opt

        def backward(self, loss: torch.Tensor) -> None:
            super().backward(loss)
            # Simulate fused post_accumulate_grad_hook with finite grads on both branches
            # even when another loss branch produced NaN.
            w_bf16.grad = torch.ones_like(w_bf16) * 0.25
            w_fp32.grad = torch.ones_like(w_fp32) * 0.25
            optimizer.step_param(w_bf16, optimizer.param_groups[0])
            optimizer.step_param(w_fp32, optimizer.param_groups[0])
            w_bf16.grad = None
            w_fp32.grad = None

    trainer = _bare_trainer(nan_guard=True)
    trainer._h3_force_deferred_nan_guard = True
    acc = _FusedAcc(optimizer)

    # 1. Valid step succeeds and updates both parameters.
    good_loss = torch.tensor(0.5)
    trainer.backward_loss(acc, good_loss)
    assert acc.called == 1
    assert isinstance(optimizer._h3_step_loss_finite, torch.Tensor)
    val, resolved = trainer._resolve_step_metrics(good_loss, {"h3/custom": torch.tensor(2.0)})
    assert val == pytest.approx(0.5)
    assert resolved["h3/custom"] == pytest.approx(2.0)
    assert optimizer._h3_step_loss_finite is None
    assert nonfinite_grad_skip_count(optimizer) == 0

    bf16_before = w_bf16.detach().clone()
    fp32_before = w_fp32.detach().clone()
    row_fp32_before = optimizer.state[w_fp32]["exp_avg_sq_row"].clone()
    step_fp32_before = optimizer.state[w_fp32]["_h3_step_device"].clone()

    # 2. Non-finite loss defers host check, masks ALL param updates (including finite-grad FP32),
    #    and raises FloatingPointError during _resolve_step_metrics while clearing guard state.
    bad_loss = torch.tensor(float("nan"))
    trainer.backward_loss(acc, bad_loss)
    assert acc.called == 2
    assert torch.equal(w_bf16, bf16_before)
    assert torch.equal(w_fp32, fp32_before)
    assert torch.equal(optimizer.state[w_fp32]["exp_avg_sq_row"], row_fp32_before)
    assert torch.equal(optimizer.state[w_fp32]["_h3_step_device"], step_fp32_before)
    assert nonfinite_grad_skip_count(optimizer) == 2

    with pytest.raises(FloatingPointError, match="Non-finite H3 training loss detected in backward_loss"):
        trainer._resolve_step_metrics(bad_loss, {})
    assert optimizer._h3_step_loss_finite is None


def test_deferred_nan_guard_accumulates_across_internal_backwards_and_flushes() -> None:
    optimizer = SimpleNamespace(_h3_nonfinite_grad_guard=True, _h3_step_loss_finite=None)
    acc = _DummyAccelerator()
    acc._h3_fused_optimizer = optimizer
    acc._h3_final_backward = True

    trainer = _bare_trainer(nan_guard=True)
    trainer._h3_force_deferred_nan_guard = True

    # First item is NaN, second item is finite -> combined flag must remain False.
    trainer._internal_backward(acc, torch.tensor(float("nan")), final=False)
    trainer._internal_backward(acc, torch.tensor(0.25), final=True)
    assert acc.called == 2
    assert isinstance(optimizer._h3_step_loss_finite, torch.Tensor)
    assert bool(optimizer._h3_step_loss_finite.item()) is False

    # Pre-save / pre-EMA flush must raise and clear stale state.
    with pytest.raises(FloatingPointError, match="Non-finite H3 training loss detected before backward: nan"):
        trainer._flush_deferred_step_guards()
    assert optimizer._h3_step_loss_finite is None
    # Second flush is a no-op.
    trainer._flush_deferred_step_guards()


def test_adafactor_triton_forwards_step_loss_finite(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import sys
    import types

    from transformers import Adafactor

    module_path = Path(__file__).resolve().parents[1] / "src" / "musubi_tuner" / "modules" / "adafactor_triton.py"
    source = module_path.read_text(encoding="utf-8")
    assert "if tl.load(nonfinite_ptr) != 0:" in source

    if "triton" not in sys.modules:
        try:
            import triton  # noqa: F401
        except ImportError:
            fake_triton = types.ModuleType("triton")
            fake_triton.jit = lambda fn: fn
            fake_triton.cdiv = lambda a, b: (a + b - 1) // b
            fake_tl = types.ModuleType("triton.language")
            fake_tl.constexpr = object
            fake_triton.language = fake_tl
            monkeypatch.setitem(sys.modules, "triton", fake_triton)
            monkeypatch.setitem(sys.modules, "triton.language", fake_tl)

    spec = importlib.util.spec_from_file_location("_test_adafactor_triton_isolated", module_path)
    assert spec is not None and spec.loader is not None
    adafactor_triton = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adafactor_triton)

    # 1. Verify _triton_matrix_step seeds nonfinite_flag=1 from loss_finite=False and freezes state.
    seen_flags: list[int] = []

    class _FakeKernel:
        def __getitem__(self, _grid):
            def _launch(*args, **kwargs):
                del kwargs
                # nonfinite_ptr is arg 3 in _row_col_sum_sq, arg 4 in _update_sum_sq, arg 5 in _apply_update
                for arg in args:
                    if isinstance(arg, torch.Tensor) and arg.dtype == torch.int32 and arg.ndim == 0:
                        seen_flags.append(int(arg.item()))

            return _launch

    monkeypatch.setattr(adafactor_triton, "_row_col_sum_sq", _FakeKernel())
    monkeypatch.setattr(adafactor_triton, "_update_sum_sq", _FakeKernel())
    monkeypatch.setattr(adafactor_triton, "_apply_update", _FakeKernel())

    param = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
    param.grad = torch.ones_like(param)
    row_state = torch.full((4,), 0.25, dtype=torch.float32)
    col_state = torch.full((4,), 0.5, dtype=torch.float32)
    step_dev = torch.tensor(3, dtype=torch.int64)
    flag = adafactor_triton._triton_matrix_step(
        param,
        param.grad,
        row_state,
        col_state,
        eps=1e-30,
        clip_threshold=1.0,
        learning_rate=1e-3,
        weight_decay=0.0,
        seed=1,
        check_finite=True,
        step_device=step_dev,
        loss_finite=torch.tensor(False),
    )
    assert int(flag.item()) == 1
    assert seen_flags == [1, 1, 1]
    assert int(step_dev.item()) == 3
    assert torch.equal(row_state, torch.full((4,), 0.25, dtype=torch.float32))
    assert torch.equal(col_state, torch.full((4,), 0.5, dtype=torch.float32))

    # 2. Verify adafactor_step_param_triton forwards optimizer._h3_step_loss_finite and increments skips.
    captured: dict = {}

    def _fake_matrix_step(*args, **kwargs):
        captured["loss_finite"] = kwargs.get("loss_finite")
        loss_finite = kwargs.get("loss_finite")
        return (~loss_finite).to(torch.int32) if isinstance(loss_finite, torch.Tensor) else torch.zeros((), dtype=torch.int32)

    opt = Adafactor([param], lr=1e-3, relative_step=False, scale_parameter=False, warmup_init=False)
    adafactor_triton.patch_adafactor_triton(opt)
    opt._h3_nonfinite_grad_guard = True
    opt._h3_step_loss_finite = torch.tensor(False)

    monkeypatch.setattr(adafactor_triton, "_supports_triton_step", lambda p, g: True)
    monkeypatch.setattr(adafactor_triton, "_triton_matrix_step", _fake_matrix_step)

    opt.step_param(param, opt.param_groups[0])
    assert captured["loss_finite"] is opt._h3_step_loss_finite
    assert int(opt._h3_nonfinite_grad_skips_device.item()) == 1


def test_resolve_step_metrics_preserves_h3_step_metrics_and_element_counts() -> None:
    from musubi_tuner.minimax_h3_train_network import _H3StepMetrics

    optimizer = SimpleNamespace(_h3_nonfinite_grad_guard=True, _h3_step_loss_finite=None)
    acc = _DummyAccelerator()
    acc._h3_fused_optimizer = optimizer
    trainer = _bare_trainer(nan_guard=True)
    trainer._h3_force_deferred_nan_guard = True

    # 1. Finite loss with _H3StepMetrics containing deferred tensors + element_counts
    metrics = _H3StepMetrics()
    metrics["h3/video_sigma_effective"] = torch.tensor(0.5)
    metrics.element_counts.append((torch.tensor(0), torch.tensor(0)))

    good_loss = torch.tensor(0.75)
    trainer.backward_loss(acc, good_loss)
    val, resolved = trainer._resolve_step_metrics(good_loss, metrics)
    assert val == pytest.approx(0.75)
    assert resolved["h3/video_sigma_effective"] == pytest.approx(0.5)
    assert resolved["h3/no_active_target"] == pytest.approx(1.0)
    assert optimizer._h3_step_loss_finite is None

    # 2. Non-finite loss with _H3StepMetrics raises FloatingPointError and clears guard
    metrics_bad = _H3StepMetrics()
    metrics_bad["h3/video_sigma_effective"] = torch.tensor(0.5)
    metrics_bad.element_counts.append((torch.tensor(10), torch.tensor(0)))

    bad_loss = torch.tensor(float("nan"))
    trainer.backward_loss(acc, bad_loss)
    with pytest.raises(FloatingPointError, match="Non-finite H3 training loss detected in backward_loss"):
        trainer._resolve_step_metrics(bad_loss, metrics_bad)
    assert optimizer._h3_step_loss_finite is None
