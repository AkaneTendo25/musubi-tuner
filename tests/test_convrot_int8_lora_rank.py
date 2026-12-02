import pytest
import torch
from torch.nn.functional import pad

from musubi_tuner.modules import convrot_int8_kernels as kernels
from musubi_tuner.modules.convrot_int8_native import scaled_int8_lora_linear_or_fallback


@pytest.mark.skipif(not torch.cuda.is_available() or not kernels.HAS_TRITON, reason="requires CUDA and Triton")
@pytest.mark.parametrize("scale_input", [False, True])
def test_fused_convrot_rank_four_matches_explicit_padding(scale_input):
    generator = torch.Generator(device="cuda").manual_seed(151)
    options = dict(device="cuda", dtype=torch.bfloat16, generator=generator)
    x = torch.randn(274, 256, **options)
    down = torch.randn(274, 16, **options)[:, :4]
    up = torch.randn(16, 384, **options)[:4]
    weights = torch.randint(-127, 128, (384, 256), device="cuda", dtype=torch.int8, generator=generator)
    scales = torch.linspace(0.005, 0.02, 384, device="cuda")
    columns = torch.linspace(0.5, 1.5, 256, device="cuda")

    def run(down_output, up_transposed):
        if scale_input:
            return scaled_int8_lora_linear_or_fallback(x, columns, weights, scales, down_output, up_transposed, x.dtype)
        return kernels.int8_lora_linear(x, weights, scales, down_output, up_transposed)

    actual = run(down, up)
    expected = run(pad(down, (0, 12)), pad(up, (0, 0, 0, 12)))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
