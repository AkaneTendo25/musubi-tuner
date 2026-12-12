from musubi_tuner.training.trainer_base import NetworkTrainer


class _Loss:
    def __init__(self, value):
        self.value = value
        self.item_calls = 0

    def detach(self):
        return self

    def item(self):
        self.item_calls += 1
        return self.value


class _LossRecorder:
    def __init__(self):
        self.loss = None

    def add(self, *, epoch, step, loss):
        self.loss = loss


def _run_loss_recording(loss_metrics, fallback_loss):
    trainer = object.__new__(NetworkTrainer)
    recorder = _LossRecorder()
    current_loss, _ = trainer._resolve_step_metrics(fallback_loss, dict(loss_metrics))
    recorder.add(epoch=1, step=2, loss=current_loss)
    return current_loss, recorder.loss


def test_loss_recorder_uses_explicit_average_without_tensor_sync():
    loss = _Loss(9.0)

    current_loss, recorded_loss = _run_loss_recording({"_loss_for_average": 0.0}, loss)

    assert current_loss == 0.0
    assert recorded_loss == 0.0
    assert loss.item_calls == 0


def test_loss_recorder_falls_back_to_detached_loss():
    loss = _Loss(2.5)

    current_loss, recorded_loss = _run_loss_recording({}, loss)

    assert current_loss == 2.5
    assert recorded_loss == 2.5
    assert loss.item_calls == 1
