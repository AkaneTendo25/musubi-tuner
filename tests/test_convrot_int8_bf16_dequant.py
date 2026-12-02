import pytest
import torch
from torch import nn

from musubi_tuner.modules import convrot_int8_kernels as kernels
from musubi_tuner.modules import convrot_int8_utils as utils


def _reference(weight, scale):
    return weight.to(torch.bfloat16) * scale.reshape(-1, 1).to(torch.bfloat16)


def test_cpu_fallback_preserves_strided_inputs_and_scale_rounding():
    weight = torch.tensor([[127, -63, 1, 2], [-3, 7, 13, -127]], dtype=torch.int8)[:, ::2]
    scale = torch.tensor([1.00390625, 0.0, 1.01171875, 0.0])[::2]
    assert not weight.is_contiguous()
    assert not scale.is_contiguous()
    torch.testing.assert_close(kernels.dequantize_int8_weight_bf16(weight, scale), _reference(weight, scale), rtol=0, atol=0)


@pytest.mark.parametrize("streamed", [False, True])
def test_opt_in_routes_bf16_dx_without_changing_gradient(monkeypatch, streamed):
    torch.manual_seed(4)
    layer = nn.Linear(8, 5, bias=False)
    model = nn.Sequential(layer)
    scale = torch.tensor([1.00390625, 1.01171875, 0.15, 0.023, 0.8], dtype=torch.float32).reshape(-1, 1)
    utils.apply_convrot_int8_monkey_patch(model, {"0.scale_weight": scale}, groupsize=4)
    layer.weight = nn.Parameter(torch.randint(-127, 128, (5, 8), dtype=torch.int8), requires_grad=False)
    layer.scale_weight = scale
    layer._musubi_h2d_streamed_weight = streamed
    original_dequantize = utils.dequantize_int8_weight_bf16
    calls = []

    def tracked(weight, row_scale):
        calls.append((weight, row_scale))
        return original_dequantize(weight, row_scale)

    monkeypatch.setattr(utils, "dequantize_int8_weight_bf16", tracked)
    inputs = torch.randn(3, 8, dtype=torch.bfloat16)
    grad = torch.randn(3, 5, dtype=torch.bfloat16)

    def dx():
        x = inputs.clone().requires_grad_()
        model(x).backward(grad)
        return x.grad

    baseline = dx()
    assert calls == []
    assert utils.enable_convrot_int8_fused_bf16_dequant(model) == 1
    actual = dx()
    assert len(calls) == 1
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)


def test_cuda_kernel_dispatch_scale_rounding_and_strided_fallback(monkeypatch):
    if not torch.cuda.is_available() or not kernels.HAS_TRITON:
        pytest.skip("CUDA and Triton required")
    weight = torch.arange(7 * 257, device="cuda", dtype=torch.int32).remainder(255).sub(127).to(torch.int8).reshape(7, 257)
    scale = torch.tensor([1.00390625, 1.01171875, -1.00390625, 0.013, 0.02, 0.67, 1.0], device="cuda")
    kernel = kernels._dequantize_int8_bf16_kernel
    launches = []

    class TrackedKernel:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def tracked(*args):
                launches.append(grid)
                return launch(*args)

            return tracked

    monkeypatch.setattr(kernels, "_dequantize_int8_bf16_kernel", TrackedKernel())
    actual = kernels.dequantize_int8_weight_bf16(weight, scale)
    torch.testing.assert_close(actual, _reference(weight, scale), rtol=0, atol=0)
    assert len(launches) == 1

    strided_weight = weight[:, ::2]
    strided_scale = torch.stack([scale, scale], dim=1)[:, 0]
    for candidate_weight, candidate_scale in ((strided_weight, scale), (weight, strided_scale)):
        actual = kernels.dequantize_int8_weight_bf16(candidate_weight, candidate_scale)
        torch.testing.assert_close(actual, _reference(candidate_weight, candidate_scale), rtol=0, atol=0)
    assert len(launches) == 1


def test_cuda_fused_bf16_dx_matches_stock(monkeypatch):
    if not torch.cuda.is_available() or not kernels.HAS_TRITON:
        pytest.skip("CUDA and Triton required")
    torch.manual_seed(5)
    weight = torch.randint(-127, 128, (12, 256), dtype=torch.int8, device="cuda")
    scale = torch.rand(12, 1, dtype=torch.float32, device="cuda")
    inputs = torch.randn(3, 256, dtype=torch.bfloat16, device="cuda")
    grad = torch.randn(3, 12, dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(
        utils,
        "int8_linear",
        lambda x, wq, *args: torch.zeros((x.shape[0], wq.shape[0]), device=x.device, dtype=x.dtype),
    )

    def dx(fused):
        x = inputs.clone().requires_grad_()
        utils.ConvRotInt8LinearFn.apply(x, weight, scale, None, 256, "bf16", "int8", None, fused).backward(grad)
        return x.grad

    torch.testing.assert_close(dx(True), dx(False), rtol=0, atol=0)
