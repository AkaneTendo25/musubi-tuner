"""AdaLN gathers retain forward rounding and accumulate repeated-index VJPs in FP32."""

import pytest
import torch

from musubi_tuner.minimax_h3.adaln_indexing import gather_adaln
from musubi_tuner.minimax_h3.residual_norm_native import _index_backward


def test_trainable_bf16_gather_backward_graph_has_fp32_index_reduction():
    from torch.fx.experimental.proxy_tensor import make_fx

    def backward(table, indices, grad):
        return torch.autograd.grad(gather_adaln(table, indices), table, grad)[0]

    table = torch.zeros(3, 4, dtype=torch.bfloat16, requires_grad=True)
    indices = torch.tensor([0, 1, 0, 2])
    graph = make_fx(backward)(table, indices, torch.ones(4, 4, dtype=table.dtype))
    reductions = [node for node in graph.graph.nodes if "index_put" in str(node.target)]

    assert reductions
    assert all(node.meta["val"].dtype == torch.float32 for node in reductions)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("batched", [False, True])
def test_gather_preserves_values_dtype_and_repeated_index_gradient(dtype, batched):
    # Strided chunks are the actual shift/scale/gate table layout.
    projection = torch.linspace(-1.013, 1.017, 54, dtype=torch.float64).reshape(3, 18).to(dtype).requires_grad_()
    table = projection.chunk(6, dim=-1)[2]
    indices = torch.tensor([0, 1, 0, 2, 0, 1])
    if batched:
        indices = torch.stack((indices, indices.roll(1)))
    actual = gather_adaln(table, indices)
    grad = (torch.arange(actual.numel(), dtype=torch.float64).reshape(actual.shape) - 7).to(dtype) / 8
    (actual_grad,) = torch.autograd.grad(actual, table, grad)
    reference = table.detach().double().requires_grad_()
    (expected_grad,) = torch.autograd.grad(reference[indices], reference, grad.double())

    assert actual.dtype == dtype
    assert torch.equal(actual, table[indices])
    torch.testing.assert_close(actual_grad, expected_grad.to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("batched", [False, True])
def test_native_backward_accumulates_shared_batches_and_indices_before_rounding(batched):
    table = torch.zeros(3, 2, dtype=torch.bfloat16)
    indices = torch.tensor([0, 1, 0, 2, 0])
    if batched:
        indices = torch.stack((indices, indices.roll(1)))
    # A separate batch sum in BF16 would erase the small contribution.
    grad = torch.tensor([256.0, 1.0, 0.0])[:, None, None].expand(3, 5, 2).clone()
    if batched:
        grad = grad[:2]
    flat = grad.to(torch.bfloat16).reshape(-1, 2)
    reference_indices = indices.reshape(-1) if batched else indices.repeat(3)
    expected = torch.zeros_like(table, dtype=torch.float64)
    expected.index_add_(0, reference_indices, flat.double())

    actual = _index_backward(table, indices, flat)

    assert torch.equal(actual, expected.to(table.dtype))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Inductor")
@pytest.mark.parametrize("batched", [False, True])
def test_compiled_bf16_gather_repeated_ones_do_not_saturate(batched):
    # On SM >= 90 an unprotected BF16 index_put can saturate after only a
    # fraction of these 7033 additions. The result must round only after sum.
    table = torch.zeros(3, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    indices = torch.zeros(7033, device="cuda", dtype=torch.int64)
    if batched:
        indices = torch.stack((indices, torch.ones_like(indices)))
    compiled = torch.compile(gather_adaln, fullgraph=True)
    actual = compiled(table, indices)
    (grad,) = torch.autograd.grad(actual, table, torch.ones_like(actual))
    expected = torch.zeros_like(table)
    expected[0] = 7033
    if batched:
        expected[1] = 7033

    assert torch.equal(actual, table[indices])
    assert torch.equal(grad, expected)


def test_final_head_preserves_forward_and_uses_safe_timestep_gathers(monkeypatch):
    from musubi_tuner.minimax_h3 import model as h3_model

    config = h3_model.MiniMaxH3TransformerConfig(
        hidden_size=8, time_embed_dim=4, in_channels=2, audio_in_channels=2, patch_size=(1, 1, 1)
    )
    head = h3_model.MiniMaxH3FinalLayer(config).to(torch.bfloat16)
    hidden = torch.randn(2, 6, 8, dtype=torch.bfloat16)
    embedding = torch.randn(2, 4, dtype=torch.bfloat16)
    timestep_indices = torch.tensor([0, 1, 0, 1, 0, 1])
    video_indices, audio_indices = torch.tensor([0, 2, 4]), torch.tensor([1, 3, 5])
    calls = []

    def tracked_gather(table, indices):
        calls.append((table.dtype, table.requires_grad, indices.clone()))
        return gather_adaln(table, indices)

    monkeypatch.setattr(h3_model, "gather_adaln", tracked_gather)
    actual = head(hidden, embedding, timestep_indices, video_indices, audio_indices)
    monkeypatch.setattr(h3_model, "gather_adaln", lambda table, indices: table[indices])
    expected = head(hidden, embedding, timestep_indices, video_indices, audio_indices)

    assert len(calls) == 2
    assert all(dtype == torch.bfloat16 and trainable for dtype, trainable, _ in calls)
    assert torch.equal(actual.video, expected.video)
    assert torch.equal(actual.audio, expected.audio)
