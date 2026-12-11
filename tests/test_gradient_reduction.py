import torch

from musubi_tuner.training.trainer_base import reduce_trainable_gradients


class ReturningReducer:
    def __init__(self):
        self.calls = []

    def reduce(self, tensor, reduction):
        assert reduction == "mean"
        self.calls.append((tensor.device, tensor.dtype))
        return tensor.clone() * 0.5


def test_reduction_uses_returned_tensor_and_preserves_gradient_buffers():
    parameters = [torch.nn.Parameter(torch.ones(2, dtype=dtype)) for dtype in (torch.float32, torch.float64)]
    for parameter in parameters:
        parameter.grad = torch.tensor([2.0, 4.0], dtype=parameter.dtype)
    old_grads = [parameter.grad for parameter in parameters]
    reducer = ReturningReducer()

    reduce_trainable_gradients(reducer, parameters)

    assert len(reducer.calls) == 2
    for parameter, old_grad in zip(parameters, old_grads):
        assert parameter.grad is old_grad
        torch.testing.assert_close(parameter.grad, torch.tensor([1.0, 2.0], dtype=parameter.dtype))


def test_reduction_rejects_sparse_gradient():
    parameter = torch.nn.Parameter(torch.ones(2))
    parameter.grad = torch.sparse_coo_tensor([[0]], [1.0], (2,))
    try:
        reduce_trainable_gradients(ReturningReducer(), [parameter])
    except ValueError as exc:
        assert "dense gradients" in str(exc)
    else:
        raise AssertionError("sparse gradient should be rejected")


def test_disjoint_rank_gradients_use_identical_slots_and_global_participation():
    payloads = [torch.tensor([2.0, 4.0, 0.0, 0.0, 1.0, 0.0, 0.0]), torch.tensor([0.0, 0.0, 6.0, 0.0, 0.0, 1.0, 0.0])]

    class PairReducer:
        def reduce(self, tensor, reduction):
            assert reduction == "mean"
            torch.testing.assert_close(tensor, payloads[rank])
            return (tensor + payloads[1 - rank]) / 2

    for rank in range(2):
        params = [torch.nn.Parameter(torch.ones(size)) for size in (2, 1, 1)]
        params[rank].grad = torch.tensor([2.0, 4.0] if rank == 0 else [6.0])
        reduce_trainable_gradients(PairReducer(), [*params, torch.nn.Parameter(torch.ones(1), requires_grad=False)])
        torch.testing.assert_close(params[0].grad, torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(params[1].grad, torch.tensor([3.0]))
        assert params[2].grad is None
